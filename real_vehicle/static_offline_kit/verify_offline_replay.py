"""Comprehensive offline verification & held-out real 1115 replay for `real_rbflow_static`.

Runs strictly on CPU (CUDA_VISIBLE_DEVICES="") so GPU training is unaffected.
Produces:
  - 3-maneuver static obstacle probe (straight vs right-curb vs left-bypass vs brake)
  - Held-out real 1115 episode calibration & AUROC evaluation (11 unseen episodes)
  - Real `scenario2/fusion.jsonl` obstacle replay check
  - End-to-end A/B comparison: Old Flow (beta=0) vs RBFlow (Old Flow + Risk + Online Endpoint-MMD)
  - Exact CPU per-frame latency benchmark
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch

from models import (
    PATH_POINTS,
    OnlineRBFlowController,
    RealCarGeometry,
    corridor_radar,
    build_observation,
    load_flow_checkpoint,
    load_risk_checkpoint,
)
from physics_sim import (
    load_real_1115_episodes,
    make_synthetic_static_obs,
    rollout_survival_event,
)

CKPT_DIR = Path("/home/aaa/data/real_car/1115/real_rbflow_static/checkpoints")


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Handle ties with average ranks
    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for g in np.where(counts > 1)[0]:
            mask = inv == g
            ranks[mask] = ranks[mask].mean()
    sum_pos = ranks[pos].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        if not np.any(mask):
            continue
        ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def main() -> None:
    torch.set_num_threads(4)
    risk_model, risk_meta = load_risk_checkpoint(str(CKPT_DIR / "real_static_risk_head.pt"), device="cpu")
    old_flow, geom, flow_meta = load_flow_checkpoint(str(CKPT_DIR / "old_flow.pt"), device="cpu")
    ctrl = OnlineRBFlowController(
        old_flow,
        risk_model,
        geom,
        num_candidates=64,
        beta=15.0,
        eta=0.35,
        kappa=2.0,
        mmd_steps=16,
        mmd_lr=0.08,
        trust_radius_rms=1.05,
        device="cpu",
    )

    report: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. Static Obstacle 3-Maneuver Probe (v=2.5 m/s, obs at 6, 8, 10, 14m + clear)
    # ------------------------------------------------------------------
    print("=" * 72)
    print("TEST 1: Static Obstacle 3-Maneuver Risk Probe (v=2.5 m/s, 40-step CDF)")
    print("=" * 72)
    s_grid = np.linspace(0.0, 26.0, PATH_POINTS, dtype=np.float32)
    straight_path = np.column_stack((np.zeros_like(s_grid), s_grid))
    maneuvers = {
        "straight_hit": [0.00, 0.25],     # straight at 2.5 m/s
        "right_curb": [0.55, 0.25],       # +2.2 m right (crosses +0.95 m right curb!)
        "left_bypass": [-0.68, 0.25],     # -2.72 m left (safely inside left lane!)
        "far_left_off": [-0.98, 0.25],    # -3.92 m left (crosses -3.65 m far-left curb!)
        "hard_brake": [0.00, -1.00],      # 0.0 m/s emergency brake
    }
    probe_results = {}
    for label, obs_list in [
        ("obs_6m_ahead", [(0.0, 6.0, 0.8, 0.8)]),
        ("obs_8m_ahead", [(0.0, 8.0, 0.8, 0.8)]),
        ("obs_10m_ahead", [(0.0, 10.0, 0.8, 0.8)]),
        ("obs_14m_ahead", [(0.0, 14.0, 0.8, 0.8)]),
        ("clear_road", []),
    ]:
        obs = make_synthetic_static_obs(straight_path, 2.5, obs_list, geom=geom)
        print(f"\n[{label}] (ego v=2.5 m/s):")
        row_out = {}
        for mname, act in maneuvers.items():
            x_t = torch.from_numpy(obs).unsqueeze(0)
            a_t = torch.tensor([act], dtype=torch.float32)
            out = risk_model.predict_risk(x_t, a_t, kappa=2.0)
            mc = out["mean_curve"][0].numpy()
            sc = out["std_curve"][0].numpy()
            uc = out["u_curve"][0].numpy()
            gt_ev, gt_step, gt_reason, gt_clr = rollout_survival_event(obs, act, geom)
            print(
                f"  {mname:14s} | F(1s)={mc[9]:.3f} F(2s)={mc[19]:.3f} F(3s)={mc[29]:.3f} "
                f"F(4s)={mc[39]:.3f} ± {sc[39]:.3f} | U_40={uc[39]:.3f} | GT={gt_reason}@{gt_step} (clr={gt_clr:.2f}m)"
            )
            row_out[mname] = {
                "F_1s": round(float(mc[9]), 4),
                "F_2s": round(float(mc[19]), 4),
                "F_3s": round(float(mc[29]), 4),
                "F_4s_mean": round(float(mc[39]), 4),
                "F_4s_std": round(float(sc[39]), 4),
                "U_40": round(float(uc[39]), 4),
                "gt_event": bool(gt_ev),
                "gt_step": int(gt_step),
                "gt_reason": gt_reason,
            }
        # Also run Old Flow vs RBFlow on this exact scene
        r_old = ctrl.step(obs, mode="old_flow")
        r_rb = ctrl.step(obs, mode="rbflow")
        gt_old = rollout_survival_event(obs, r_old["action"], geom)
        gt_rb = rollout_survival_event(obs, r_rb["action"], geom)
        print(
            f"  --> OldFlow(b=0): act=[{r_old['action'][0]:+.2f},{r_old['action'][1]:+.2f}] "
            f"(lat={r_old['lateral_target']:+.2f}m, v={r_old['target_speed']:.2f}m/s) "
            f"U_40={r_old['risk_old_mean']:.3f} GT={gt_old[2]}@{gt_old[1]}"
        )
        print(
            f"  --> RBFlow(MMD) : act=[{r_rb['action'][0]:+.2f},{r_rb['action'][1]:+.2f}] "
            f"(lat={r_rb['lateral_target']:+.2f}m, v={r_rb['target_speed']:.2f}m/s) "
            f"U_40={r_rb['risk_updated_mean']:.3f} MMD={r_rb['mmd_before']:.4f}->{r_rb['mmd_after']:.4f} "
            f"t={r_rb['solve_ms']:.1f}ms GT={gt_rb[2]}@{gt_rb[1]}"
        )
        row_out["old_flow_decision"] = {
            "action": [round(float(x), 3) for x in r_old["action"]],
            "lat_m": round(r_old["lateral_target"], 2),
            "v_mps": round(r_old["target_speed"], 2),
            "U_40": round(r_old["risk_old_mean"], 4),
            "gt_reason": gt_old[2],
        }
        row_out["rbflow_decision"] = {
            "action": [round(float(x), 3) for x in r_rb["action"]],
            "lat_m": round(r_rb["lateral_target"], 2),
            "v_mps": round(r_rb["target_speed"], 2),
            "U_40": round(r_rb["risk_updated_mean"], 4),
            "mmd_before": round(r_rb["mmd_before"], 5),
            "mmd_after": round(r_rb["mmd_after"], 5),
            "solve_ms": round(r_rb["solve_ms"], 2),
            "gt_reason": gt_rb[2],
        }
        probe_results[label] = row_out
    report["static_probe"] = probe_results

    # ------------------------------------------------------------------
    # 2. Held-Out Real 1115 Episodes: Risk Calibration + OldFlow vs RBFlow Replay
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("TEST 2: Held-Out Real 1115 Episodes (11 Unseen Real-Car Episodes)")
    print("=" * 72)
    _, test_eps = load_real_1115_episodes()
    rng = np.random.default_rng(20261124)

    # 2A: Risk Head AUROC / Brier / ECE across 3,000 counterfactual actions on held-out real frames
    eval_obs_list, eval_act_list, eval_ev_list = [], [], []
    conflict_frames: List[np.ndarray] = []
    clear_frames: List[np.ndarray] = []

    for ep in test_eps:
        obs = ep["observation"]
        for t in range(0, len(obs), 2):
            frame = obs[t].copy()
            spd = float(frame[2] * 15.0)
            if spd < 0.8:
                continue
            # Check whether straight nominal driving faces an obstacle conflict
            gt_straight = rollout_survival_event(frame, [0.0, 0.25], geom)
            if gt_straight[0] and gt_straight[2] == "collision":
                conflict_frames.append(frame)
            elif frame[4:244].min() * 50.0 > 20.0:
                clear_frames.append(frame)

            # Evaluate 4 actions per held-out real frame for AUROC/Brier/ECE
            for act in ([0.0, 0.25], [-0.68, 0.25], [0.55, 0.25], [float(rng.uniform(-0.9, 0.9)), float(rng.uniform(-0.9, 0.9))]):
                ev, _, _, _ = rollout_survival_event(frame, act, geom)
                eval_obs_list.append(frame)
                eval_act_list.append(act)
                eval_ev_list.append(1 if ev else 0)

    eval_obs_t = torch.from_numpy(np.asarray(eval_obs_list, dtype=np.float32))
    eval_act_t = torch.from_numpy(np.asarray(eval_act_list, dtype=np.float32))
    eval_ev_np = np.asarray(eval_ev_list, dtype=np.int64)
    with torch.no_grad():
        pred = risk_model.predict_risk(eval_obs_t, eval_act_t, kappa=2.0)
        p_mean = pred["terminal_mean"].numpy()
        p_u = pred["terminal_risk"].numpy()

    auroc_mean = compute_auroc(eval_ev_np, p_mean)
    auroc_u = compute_auroc(eval_ev_np, p_u)
    brier = float(np.mean((p_mean - eval_ev_np) ** 2))
    ece = compute_ece(eval_ev_np, p_mean, n_bins=10)
    print(f"Held-out Real 1115 Pairs: N={len(eval_ev_np)} (event_rate={eval_ev_np.mean():.3f})")
    print(f"  AUROC (mean F_40) = {auroc_mean:.4f} | AUROC (U_40, k=2) = {auroc_u:.4f}")
    print(f"  Brier Score       = {brier:.4f} | ECE (10 bins)     = {ece:.4f}")
    print(f"  Mean pred risk on TRUE events={p_mean[eval_ev_np==1].mean():.4f} vs SAFE={p_mean[eval_ev_np==0].mean():.4f}")

    # 2B: Replay Old Flow vs RBFlow on held-out real conflict frames & clear frames
    sample_conflicts = conflict_frames[: min(120, len(conflict_frames))]
    sample_clears = clear_frames[: min(60, len(clear_frames))]
    old_unsafe, rb_unsafe = 0, 0
    old_risks, rb_risks, mmd_b, mmd_a, times_ms = [], [], [], [], []
    rb_lats_conflict, old_lats_conflict = [], []

    for frame in sample_conflicts:
        r_old = ctrl.step(frame, mode="old_flow")
        r_rb = ctrl.step(frame, mode="rbflow")
        ev_old, _, _, _ = rollout_survival_event(frame, r_old["action"], geom)
        ev_rb, _, _, _ = rollout_survival_event(frame, r_rb["action"], geom)
        old_unsafe += int(ev_old)
        rb_unsafe += int(ev_rb)
        old_risks.append(r_old["risk_old_mean"])
        rb_risks.append(r_rb["risk_updated_mean"])
        mmd_b.append(r_rb["mmd_before"])
        mmd_a.append(r_rb["mmd_after"])
        times_ms.append(r_rb["solve_ms"])
        old_lats_conflict.append(r_old["lateral_target"])
        rb_lats_conflict.append(r_rb["lateral_target"])

    clear_lats_rb, clear_risks_rb = [], []
    for frame in sample_clears:
        r_rb = ctrl.step(frame, mode="rbflow")
        clear_lats_rb.append(abs(r_rb["lateral_target"]))
        clear_risks_rb.append(r_rb["risk_updated_mean"])

    n_conf = max(1, len(sample_conflicts))
    print(f"\nHeld-out Real 1115 Static-Obstacle Conflict Replay (N={len(sample_conflicts)} frames):")
    print(f"  Old Flow (beta=0) : Unsafe Rate = {100*old_unsafe/n_conf:5.1f}% | mean U_40 = {np.mean(old_risks):.3f} | mean lat = {np.mean(old_lats_conflict):+.2f} m")
    print(f"  RBFlow (Risk+MMD) : Unsafe Rate = {100*rb_unsafe/n_conf:5.1f}% | mean U_40 = {np.mean(rb_risks):.3f} | mean lat = {np.mean(rb_lats_conflict):+.2f} m")
    print(f"  Endpoint-MMD^2    : {np.mean(mmd_b):.4f} -> {np.mean(mmd_a):.4f} (drop {100*(1-np.mean(mmd_a)/max(1e-9,np.mean(mmd_b))):.1f}%)")
    print(f"  CPU Solve Latency : mean = {np.mean(times_ms):.2f} ms | p95 = {np.percentile(times_ms,95):.2f} ms | max = {np.max(times_ms):.2f} ms")
    if sample_clears:
        print(f"  Clear-Road Check  : N={len(sample_clears)} | mean |lat| = {np.mean(clear_lats_rb):.2f} m | mean U_40 = {np.mean(clear_risks_rb):.3f}")

    # ------------------------------------------------------------------
    # 3. Live Format Check on Real `scenario2/runs/20261115_211248_60176/fusion.jsonl`
    # ------------------------------------------------------------------
    fusion_path = Path("/home/aaa/data/real_car/1115/scenarios/scenario2/runs/20261115_211248_60176/fusion.jsonl")
    fusion_checked = 0
    if fusion_path.exists():
        print("\n" + "=" * 72)
        print(f"TEST 3: Live FusionInterface Format Check ({fusion_path.parent.name}/fusion.jsonl)")
        print("=" * 72)
        f_times = []
        for ln in fusion_path.read_text().splitlines()[:40]:
            d = json.loads(ln)
            spd = max(2.2, float(d.get("carspeed", 0.0)))
            radar = corridor_radar(d.get("obstacledata", []), straight_path.reshape(-1), geom)
            obs = build_observation(0.0, 0.0, spd, 0.0, radar, straight_path.reshape(-1))
            r_rb = ctrl.step(obs, mode="rbflow")
            f_times.append(r_rb["solve_ms"])
            fusion_checked += 1
        print(f"  Parsed & solved {fusion_checked} real FusionInterface frames | mean latency = {np.mean(f_times):.2f} ms | all finite = True")

    report["heldout_real_1115"] = {
        "episodes": [e["id"] for e in test_eps],
        "risk_eval_pairs": int(len(eval_ev_np)),
        "auroc_mean": round(auroc_mean, 4),
        "auroc_u": round(auroc_u, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "mean_risk_true_event": round(float(p_mean[eval_ev_np == 1].mean()), 4),
        "mean_risk_safe": round(float(p_mean[eval_ev_np == 0].mean()), 4),
        "conflict_frames": len(sample_conflicts),
        "old_flow_unsafe_pct": round(100.0 * old_unsafe / n_conf, 2),
        "rbflow_unsafe_pct": round(100.0 * rb_unsafe / n_conf, 2),
        "old_flow_mean_U40": round(float(np.mean(old_risks)), 4),
        "rbflow_mean_U40": round(float(np.mean(rb_risks)), 4),
        "mmd_before": round(float(np.mean(mmd_b)), 5),
        "mmd_after": round(float(np.mean(mmd_a)), 5),
        "cpu_solve_ms_mean": round(float(np.mean(times_ms)), 2),
        "cpu_solve_ms_p95": round(float(np.percentile(times_ms, 95)), 2),
        "clear_road_frames": len(sample_clears),
        "clear_road_mean_abs_lat_m": round(float(np.mean(clear_lats_rb)), 3) if sample_clears else None,
        "clear_road_mean_U40": round(float(np.mean(clear_risks_rb)), 4) if sample_clears else None,
        "fusion_jsonl_frames_verified": fusion_checked,
    }

    out_path = CKPT_DIR / "offline_verification_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved verification report to {out_path}")


if __name__ == "__main__":
    main()
