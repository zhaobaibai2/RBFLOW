#!/usr/bin/env python3
"""5-second post-field-test paper figure (Fig. 9) & quantitative table (Table VIII) generator.

Reads real-vehicle `frames.jsonl` logs recorded by `ros2_rbflow_static_node.py`
for Control (`old_flow`) and Experimental (`rbflow`) runs, and produces:
  1. `fig9_real_vehicle_rbflow.{png,pdf}`:
       (a) Closed-loop spatial trajectories (Old Flow vs RBFlow) with campus road & obstacle
       (b) Time-aligned 4-probe risk evolution U_40(t) + ego speed / lateral offset / d_min(t)
       (c) Representative conflict-state Flow distribution transfer (4,096 independent samples):
           Old Flow KDE -> 64-candidate Risk-Aware Target P* -> Updated Flow KDE (with SW1 & MMD^2)
  2. `table_viii_real_vehicle.{md,tex}` & `table_viii_metrics.json`:
       - Candidate layer (N=64): Uniform, Q-only, Risk-Action Mismatch, RBFlow
       - Generated Flow layer (4,096 independent samples): Old Flow, Weighted-CFM, RBFlow (Endpoint-MMD)
       - Closed-loop real-vehicle summary: Old Flow vs RBFlow

Usage:
  # On real field logs from Kaiyi Orin:
  python3 plot_real_car_results.py --old-dir field_logs/<old_run> --rbflow-dir field_logs/<rbflow_run> --out-dir paper_outputs

  # Offline end-to-end verification (generates realistic replay logs on real 1115 geometry & plots):
  python3 plot_real_car_results.py --demo-offline --out-dir sample_paper_outputs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

from models import (
    OBSERVATION_DIM,
    PATH_POINTS,
    OnlineRBFlowController,
    RealCarGeometry,
    decode_action_to_plan,
    frozen_kernel_scales,
    load_flow_checkpoint,
    load_risk_checkpoint,
    nominal_task_utility,
    sliced_wasserstein_1_2d,
    weighted_mmd2,
)
from physics_sim import make_synthetic_static_obs, rollout_survival_event

DEFAULT_DIR = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def fit_weighted_cfm_head(
    ctrl: OnlineRBFlowController,
    obs_344: np.ndarray,
    candidates: np.ndarray,
    p_star: np.ndarray,
    *,
    steps: int = 24,
    lr: float = 0.08,
    seed: int = 9109,
):
    """Fit Weighted-CFM baseline on the exact same velocity head (w2, b2) for fair Table VIII ablation."""
    obs_t = torch.as_tensor(obs_344, dtype=torch.float32, device=ctrl.device)
    with torch.no_grad():
        feat_n = ctrl.old_flow.extractor(obs_t.unsqueeze(0)).expand(len(candidates), -1)
    y_act = torch.as_tensor(candidates, dtype=torch.float32, device=ctrl.device)
    y_end = torch.atanh(y_act.clamp(-0.99, 0.99))
    w_p = torch.as_tensor(p_star, dtype=torch.float32, device=ctrl.device)
    w_p = w_p / w_p.sum().clamp(min=1e-12)

    w0, b0, w1, b1, w2_base, b2_base = ctrl.base_params
    w2 = w2_base.clone().detach().requires_grad_(True)
    b2 = b2_base.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([w2, b2], lr=lr)
    gen = torch.Generator(device=ctrl.device).manual_seed(seed)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z0 = torch.randn(y_end.shape, generator=gen, device=ctrl.device)
        t = torch.rand((len(y_end), 1), generator=gen, device=ctrl.device)
        zt = (1.0 - t) * z0 + t * y_end
        params = (w0, b0, w1, b1, w2, b2)
        v_pred = ctrl.old_flow.velocity_from_feat(feat_n, zt, t, params)
        per_cand = ((v_pred - (y_end - z0)) ** 2).sum(dim=-1)
        loss = (w_p * per_cand).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w2, b2], max_norm=3.0)
        opt.step()
    return (w2.detach().clone(), b2.detach().clone())


def simulate_demo_episode(
    ctrl: OnlineRBFlowController,
    mode: str,
    geom: RealCarGeometry,
    out_dir: Path,
    *,
    obs_x_world: float = 14.5,
    obs_y_world: float = 0.0,
    obs_size: Tuple[float, float] = (0.8, 0.8),
    v_init: float = 2.4,
    dt: float = 0.10,
    max_steps: int = 135,
) -> Path:
    """Closed-loop kinematic replay on campus road geometry (Y = forward, X = right-positive)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x_pos = 0.0      # right-positive lateral position (m), 0 = ego lane center
    y_pos = 0.0      # forward progress (m)
    yaw_rad = 0.0    # 0 = straight along +Y (forward); positive yaw tilts right (+X)
    v = v_init
    prev_act = np.array([0.0, 0.25], dtype=np.float32)
    s_grid = np.linspace(0.0, 26.0, PATH_POINTS, dtype=np.float32)

    records = []
    t_wall0 = time.time()
    for step in range(max_steps):
        # Nominal lane centerline in vehicle RFU frame: centerline is at world X=0
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        dx_w = 0.0 - x_pos
        dy_w = s_grid
        path_r = cy * dx_w - sy * dy_w
        path_f = sy * dx_w + cy * dy_w
        path_rfu = np.column_stack((path_r, path_f)).astype(np.float32)

        # Static obstacle at world (obs_y_world=right, obs_x_world=forward)
        odx = obs_y_world - x_pos
        ody = obs_x_world - y_pos
        obs_r = cy * odx - sy * ody
        obs_f = sy * odx + cy * ody
        obstacles = [(obs_r, obs_f, obs_size[0], obs_size[1])] if -2.5 <= obs_f <= 35.0 else []

        obs_344 = make_synthetic_static_obs(
            path_rfu, v, obstacles, error_yaw=yaw_rad, error_distance=x_pos, geom=geom
        )
        res = ctrl.step(obs_344, mode=mode, include_probes=True)
        raw_act = np.asarray(res["action"], dtype=np.float32)
        smooth_act = prev_act + 0.45 * (raw_act - prev_act)
        prev_act = smooth_act.astype(np.float32)

        plan_xy, v_target, lat_target = decode_action_to_plan(obs_344, smooth_act, geom, is_obs=True)
        v_target = float(np.clip(v_target, 0.0, 2.5))
        d_min = math.hypot(odx, ody) - 0.5 * max(obs_size)
        d_radar = float(np.min(obs_344[4:244]) * 50.0)

        # Pure-tracking lateral control (7.5 m MPC preview matching horizon=12*0.5s)
        look_idx = min(len(plan_xy) - 1, max(4, int(round(7.5 / (26.0 / (PATH_POINTS - 1))))))
        lx, ly = float(plan_xy[look_idx, 0]), float(plan_xy[look_idx, 1])
        ld2 = max(4.0, lx * lx + ly * ly)
        curvature = float(np.clip(2.0 * lx / ld2, -0.18, 0.18))
        steer_wheel_deg = math.degrees(math.atan(curvature * 1.50)) * 16.0

        rec = {
            "timestamp": t_wall0 + step * dt,
            "seq": step + 1,
            "mode": mode,
            "live": False,
            "pose": {"x": round(x_pos, 4), "y": round(y_pos, 4), "yaw_deg": round(math.degrees(yaw_rad), 3)},
            "v_ego": round(v, 3),
            "actual_steering_deg": round(steer_wheel_deg, 2),
            "command_steering_deg": round(steer_wheel_deg, 2),
            "d_min_m": round(max(0.0, d_min), 3),
            "d_radar_m": round(d_radar, 3),
            "obstacle_world": {"right_x": obs_y_world, "forward_y": obs_x_world, "length": obs_size[0], "width": obs_size[1]},
            "obs_344": [round(float(val), 5) for val in obs_344.tolist()],
            "old_mean_action": [round(float(val), 4) for val in res["old_mean_action"].tolist()],
            "exec_action": [round(float(val), 4) for val in smooth_act.tolist()],
            "lateral_target_m": round(float(lat_target), 3),
            "target_speed_mps": round(v_target, 3),
            "risk_old_U40": round(float(res["risk_old_mean"]), 4),
            "risk_updated_U40": round(float(res["risk_updated_mean"]), 4),
            "risk_curve_selected_40": [round(float(val), 4) for val in res["risk_curve_selected"].tolist()],
            "probe_risk_curves_40": res["probe_risk_curves_40"],
            "candidates_64": [[round(float(a), 4), round(float(b), 4)] for a, b in res["old_particles"].tolist()],
            "candidates_risk_U40": [round(float(val), 4) for val in res["candidates_risk"].tolist()],
            "candidates_q": [round(float(val), 4) for val in res["candidates_q"].tolist()],
            "p_star_64": [round(float(val), 6) for val in res["p_star"].tolist()],
            "old_flow_particles": [[round(float(a), 4), round(float(b), 4)] for a, b in res["old_particles"].tolist()],
            "updated_flow_particles": [[round(float(a), 4), round(float(b), 4)] for a, b in res["updated_particles"].tolist()],
            "mmd_before": round(float(res["mmd_before"]), 5),
            "mmd_after": round(float(res["mmd_after"]), 5),
            "sw1_before": round(float(res["sw1_before"]), 5),
            "sw1_after": round(float(res["sw1_after"]), 5),
            "solve_ms": round(float(res["solve_ms"]), 2),
        }
        records.append(rec)

        # Terminate Old Flow if it collides with the obstacle (simulating safety driver E-stop!)
        if d_min < 0.95:
            rec["safety_takeover_or_collision"] = True
            break
        if y_pos >= obs_x_world + 10.0:
            break

        # Advance vehicle kinematics
        dv = v_target - v
        v = min(v_target, v + geom.max_accel_mps2 * dt) if dv >= 0 else max(v_target, v - geom.max_decel_mps2 * dt)
        x_pos += v * math.sin(yaw_rad) * dt
        y_pos += v * math.cos(yaw_rad) * dt
        yaw_rad = float(np.clip(yaw_rad + v * curvature * dt, -0.75, 0.75))

    jsonl_path = out_dir / "frames.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return out_dir


def evaluate_table_viii(
    ctrl: OnlineRBFlowController,
    rb_frames: List[Dict],
    old_frames: List[Dict],
    geom: RealCarGeometry,
    n_indep: int = 4096,
) -> Tuple[Dict, Dict]:
    """Compute full Table VIII (Candidate 64 + Generated 4096) on real logged conflict obs_344."""
    # Select real conflict frames where straight-ahead probe risk > 0.50 (up to 12 evenly spaced states)
    conflict = [f for f in rb_frames if f["probe_risk_curves_40"]["straight"][-1] >= 0.50]
    if not conflict:
        conflict = rb_frames[:: max(1, len(rb_frames) // 8)]
    if len(conflict) > 12:
        idx = np.linspace(0, len(conflict) - 1, 12, dtype=int)
        conflict = [conflict[i] for i in idx]

    rng = np.random.default_rng(9109)
    cand_acc = {k: {"pred_risk": [], "emp_haz": [], "low_q_mass": [], "q_util": []}
                for k in ("Uniform", "Q-only", "Risk-Action Mismatch", "RBFlow")}
    gen_acc = {k: {"sw1": [], "mmd2": [], "emp_haz": [], "pred_risk": []}
               for k in ("Old Flow", "Weighted-CFM", "RBFlow (Endpoint-MMD)")}

    rep_state = None
    best_rep_score = -1.0

    for ci, fr in enumerate(conflict):
        obs = np.asarray(fr["obs_344"], dtype=np.float32)
        res = ctrl.step(obs, mode="rbflow", include_probes=True)
        cands = res["old_particles"]          # [64, 2]
        r_hat = res["candidates_risk"]        # [64]
        q_hat = res["candidates_q"]           # [64]
        p_rb = res["p_star"]                  # [64]

        # Empirical physical hazard on the 64 candidates
        emp_64 = np.array([1.0 if rollout_survival_event(obs, a, geom)[0] else 0.0 for a in cands], dtype=np.float64)
        low_q_mask = r_hat <= np.quantile(r_hat, 0.25)

        p_unif = np.full(len(cands), 1.0 / len(cands), dtype=np.float64)
        q_logits = (q_hat - q_hat.max()) / ctrl.eta
        p_qonly = np.exp(q_logits) / np.exp(q_logits).sum()
        perm_r = rng.permutation(r_hat)
        mm_logits = (q_hat - ctrl.beta * perm_r) / ctrl.eta
        mm_logits -= mm_logits.max()
        p_mismatch = np.exp(mm_logits) / np.exp(mm_logits).sum()

        for name, w in [
            ("Uniform", p_unif),
            ("Q-only", p_qonly),
            ("Risk-Action Mismatch", p_mismatch),
            ("RBFlow", p_rb),
        ]:
            cand_acc[name]["pred_risk"].append(float(np.sum(w * r_hat)))
            cand_acc[name]["emp_haz"].append(float(np.sum(w * emp_64)))
            cand_acc[name]["low_q_mass"].append(float(np.sum(w[low_q_mask])))
            cand_acc[name]["q_util"].append(float(np.sum(w * q_hat)))

        # Generated Flow layer (4,096 independent samples!)
        wcfm_head = fit_weighted_cfm_head(ctrl, obs, cands, p_rb, steps=24, lr=0.08, seed=9109 + ci)
        rb_head = res["updated_head_params"]

        samp_old = ctrl.sample_independent(obs, n_samples=n_indep, head_params=None, seed=1000 + ci)
        samp_wcfm = ctrl.sample_independent(obs, n_samples=n_indep, head_params=wcfm_head, seed=2000 + ci)
        samp_rb = ctrl.sample_independent(obs, n_samples=n_indep, head_params=rb_head, seed=3000 + ci)

        scales = frozen_kernel_scales(torch.as_tensor(cands, dtype=torch.float32))
        cands_t = torch.as_tensor(cands, dtype=torch.float32)
        p_rb_t = torch.as_tensor(p_rb, dtype=torch.float32)

        for name, samp in [
            ("Old Flow", samp_old),
            ("Weighted-CFM", samp_wcfm),
            ("RBFlow (Endpoint-MMD)", samp_rb),
        ]:
            sw1 = sliced_wasserstein_1_2d(samp, cands, p_rb, n_projections=64)
            # Subsample 256 for fast exact MMD^2 estimate against 64 target
            mmd2_val = float(
                weighted_mmd2(
                    torch.as_tensor(samp[:256], dtype=torch.float32), cands_t, p_rb_t, scales
                ).item()
            )
            # Fast vectorized predicted risk on all 4,096 samples + empirical hazard on 256 subset
            with torch.no_grad():
                x_rep = torch.from_numpy(obs).unsqueeze(0).expand(len(samp), -1)
                pr = ctrl.risk_head.predict_risk(x_rep, torch.from_numpy(samp), kappa=ctrl.kappa)["terminal_risk"].mean().item()
            emp_sub = np.mean([1.0 if rollout_survival_event(obs, a, geom)[0] else 0.0 for a in samp[:256]])
            gen_acc[name]["sw1"].append(sw1)
            gen_acc[name]["mmd2"].append(mmd2_val)
            gen_acc[name]["emp_haz"].append(float(emp_sub))
            gen_acc[name]["pred_risk"].append(float(pr))

    # Pick representative conflict frame during active bypass decision (prefer d_min in [5.5, 11.5]m)
        in_window = 1.5 if 5.5 <= fr["d_min_m"] <= 11.5 else 0.7
        rep_score = in_window * float(fr["probe_risk_curves_40"]["straight"][-1]) * (1.0 - float(res["risk_updated_mean"])) * (1.0 + abs(float(res["action"][0])))
        if rep_score > best_rep_score:
            best_rep_score = rep_score
            rep_state = {
                "seq": fr["seq"],
                "d_min_m": fr["d_min_m"],
                "v_ego": fr["v_ego"],
                "cands_64": cands,
                "cands_risk": r_hat,
                "p_star": p_rb,
                "samp_old_4096": samp_old,
                "samp_rb_4096": samp_rb,
                "sw1_old": sliced_wasserstein_1_2d(samp_old, cands, p_rb, n_projections=64),
                "sw1_rb": sliced_wasserstein_1_2d(samp_rb, cands, p_rb, n_projections=64),
                "mmd_old": float(res["mmd_before"]),
                "mmd_rb": float(res["mmd_after"]),
            }

    summary = {
        "num_conflict_states": len(conflict),
        "independent_samples_per_state": n_indep,
        "candidate_layer": {
            k: {m: round(float(np.mean(v)), 4) for m, v in d.items()} for k, d in cand_acc.items()
        },
        "generated_layer": {
            k: {m: round(float(np.mean(v)), 4) for m, v in d.items()} for k, d in gen_acc.items()
        },
        "closed_loop": {
            "old_flow": {
                "frames": len(old_frames),
                "min_clearance_m": round(float(min(f["d_min_m"] for f in old_frames)), 3),
                "max_risk_U40": round(float(max(f["risk_old_U40"] for f in old_frames)), 4),
                "mean_risk_U40": round(float(np.mean([f["risk_old_U40"] for f in old_frames])), 4),
                "takeover_or_collision": any(f.get("safety_takeover_or_collision", False) for f in old_frames),
            },
            "rbflow": {
                "frames": len(rb_frames),
                "min_clearance_m": round(float(min(f["d_min_m"] for f in rb_frames)), 3),
                "max_risk_U40": round(float(max(f["risk_updated_U40"] for f in rb_frames)), 4),
                "mean_risk_U40": round(float(np.mean([f["risk_updated_U40"] for f in rb_frames])), 4),
                "mean_solve_ms": round(float(np.mean([f["solve_ms"] for f in rb_frames])), 2),
                "takeover_or_collision": any(f.get("safety_takeover_or_collision", False) for f in rb_frames),
            },
        },
    }
    return summary, rep_state


def render_fig9(old_frames: List[Dict], rb_frames: List[Dict], rep_state: Dict, out_dir: Path) -> None:
    """Render publication-grade T-ITS Fig. 9 (PNG + PDF)."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 150,
    })

    fig = plt.figure(figsize=(13.5, 10.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1.05, 1.15])

    # ---- Panel (a): Spatial Closed-Loop Trajectory Comparison ----
    ax_traj = fig.add_subplot(gs[0, :])
    old_x = np.array([f["pose"]["x"] for f in old_frames])
    old_y = np.array([f["pose"]["y"] for f in old_frames])
    rb_x = np.array([f["pose"]["x"] for f in rb_frames])
    rb_y = np.array([f["pose"]["y"] for f in rb_frames])

    y_max = max(float(rb_y.max()), float(old_y.max()), 18.0) + 2.0
    # Campus road boundaries (forward = horizontal axis for wide readability, lateral = vertical: +left up, +right down)
    # Flip vertical sign so Left is UP (+), Right curb is DOWN (-)!
    ax_traj.axhspan(-1.5, 4.5, color="#f4f6f9", zorder=0)
    ax_traj.axhline(-1.5, color="#333333", lw=2.0, label="Right curb (+1.5 m)")
    ax_traj.axhline(4.5, color="#333333", lw=2.0, ls="-", label="Far-left road edge (-4.5 m)")
    ax_traj.axhline(1.5, color="#d4a017", lw=1.4, ls="--", label="Yellow dashed centerline")
    ax_traj.axhline(0.0, color="#9aa4b2", lw=0.9, ls=":")

    # Draw static obstacle if logged
    if "obstacle_world" in rb_frames[0]:
        ob = rb_frames[0]["obstacle_world"]
        rect = patches.Rectangle(
            (ob["forward_y"] - ob["length"] / 2.0, -ob["right_x"] - ob["width"] / 2.0),
            ob["length"], ob["width"],
            facecolor="#d9534f", edgecolor="#7f1d1d", lw=1.5, zorder=4, label="Static Obstacle (Cone/Box)"
        )
        ax_traj.add_patch(rect)

    ax_traj.plot(old_y, -old_x, color="#e15759", lw=2.4, ls="--", label="Old Flow ($\\beta=0$, obstacle-blind)", zorder=5)
    ax_traj.plot(rb_y, -rb_x, color="#1f77b4", lw=2.8, label="RBFlow (Old Flow + Risk + Online Endpoint-MMD)", zorder=6)
    ax_traj.scatter([old_y[-1]], [-old_x[-1]], color="#b91c1c", marker="X", s=110, zorder=7, label="Old Flow safety stop / collision")

    ax_traj.set_xlim(-0.5, y_max)
    ax_traj.set_ylim(-2.2, 5.1)
    ax_traj.set_xlabel("Longitudinal Progress along Road (m)")
    ax_traj.set_ylabel("Lateral Position (m, Left > 0)")
    ax_traj.set_title("(a) Real-Vehicle Closed-Loop Static Obstacle Avoidance Trajectory (Old Flow vs. RBFlow)")
    ax_traj.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92)
    ax_traj.grid(alpha=0.25)

    # ---- Panel (b1): Real-Time 4-Probe Risk Evolution U_40(t) ----
    ax_r = fig.add_subplot(gs[1, :2])
    t_rb = np.array([f["timestamp"] - rb_frames[0]["timestamp"] for f in rb_frames])
    t_old = np.array([f["timestamp"] - old_frames[0]["timestamp"] for f in old_frames])
    ax_r.plot(t_rb, [f["probe_risk_curves_40"]["straight"][-1] for f in rb_frames], color="#d62728", lw=1.8, ls=":", label="Probe: Straight $U_{40}$")
    ax_r.plot(t_rb, [f["probe_risk_curves_40"]["right_curb"][-1] for f in rb_frames], color="#ff7f0e", lw=1.4, ls="-.", label="Probe: Right Curb $U_{40}$")
    ax_r.plot(t_rb, [f["probe_risk_curves_40"]["left_bypass"][-1] for f in rb_frames], color="#2ca02c", lw=1.8, ls="--", label="Probe: Left Bypass $U_{40}$")
    ax_r.plot(t_old, [f["risk_old_U40"] for f in old_frames], color="#e15759", lw=2.0, alpha=0.8, label="Executed Old Flow $U_{40}$")
    ax_r.plot(t_rb, [f["risk_updated_U40"] for f in rb_frames], color="#1f77b4", lw=2.6, label="Executed RBFlow $U_{40}$")
    ax_r.set_ylim(-0.04, 1.08)
    ax_r.set_xlabel("Time (s)")
    ax_r.set_ylabel("4.0 s Conservative Risk $U_{40}$")
    ax_r.set_title("(b1) Real-Time Survival Risk Probes vs. Executed Action Risk")
    ax_r.legend(loc="center right", ncol=2, frameon=True, framealpha=0.92)
    ax_r.grid(alpha=0.25)

    # ---- Panel (b2): Speed & Clearance Evolution ----
    ax_k = fig.add_subplot(gs[1, 2])
    ax_k.plot(t_old, [f["v_ego"] for f in old_frames], color="#e15759", ls="--", lw=1.8, label="Old Flow speed (m/s)")
    ax_k.plot(t_rb, [f["v_ego"] for f in rb_frames], color="#1f77b4", lw=2.2, label="RBFlow speed (m/s)")
    ax_k2 = ax_k.twinx()
    ax_k2.plot(t_old, [f["d_min_m"] for f in old_frames], color="#e15759", ls=":", lw=1.4, alpha=0.8, label="Old Flow $d_{\\min}$ (m)")
    ax_k2.plot(t_rb, [f["d_min_m"] for f in rb_frames], color="#2ca02c", ls="-.", lw=1.8, label="RBFlow $d_{\\min}$ (m)")
    ax_k.set_xlabel("Time (s)")
    ax_k.set_ylabel("Vehicle Speed (m/s)")
    ax_k2.set_ylabel("Obstacle Clearance $d_{\\min}$ (m)")
    ax_k.set_title("(b2) Speed & Obstacle Clearance")
    h1, l1 = ax_k.get_legend_handles_labels()
    h2, l2 = ax_k2.get_legend_handles_labels()
    ax_k.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5)
    ax_k.grid(alpha=0.25)

    # ---- Panel (c): 2D Flow Distribution Transfer (4,096 samples) ----
    if rep_state is not None:
        cands = rep_state["cands_64"]
        c_risk = rep_state["cands_risk"]
        p_star = rep_state["p_star"]
        s_old = rep_state["samp_old_4096"]
        s_rb = rep_state["samp_rb_4096"]

        ax_c1 = fig.add_subplot(gs[2, 0])
        ax_c1.hist2d(s_old[:, 0], s_old[:, 1], bins=36, range=[[-1, 1], [-1, 1]], cmap="Blues", density=True)
        ax_c1.axvline(0.0, color="#666666", ls=":", lw=1.0)
        ax_c1.set_title(f"(c1) Old Flow (4096 samples)\nSW1={rep_state['sw1_old']:.3f}, MMD²={rep_state['mmd_old']:.3f}")
        ax_c1.set_xlabel("$a_{\\mathrm{lat}}$ (Left < 0, Right > 0)")
        ax_c1.set_ylabel("$a_{\\mathrm{lon}}$ (Brake < 0, Cruise > 0)")

        ax_c2 = fig.add_subplot(gs[2, 1])
        sizes = 25.0 + 1800.0 * p_star
        sc = ax_c2.scatter(cands[:, 0], cands[:, 1], s=sizes, c=c_risk, cmap="RdYlGn_r", vmin=0.0, vmax=1.0, edgecolors="k", linewidths=0.5)
        ax_c2.axvline(0.0, color="#666666", ls=":", lw=1.0)
        ax_c2.set_xlim(-1, 1)
        ax_c2.set_ylim(-1, 1)
        ax_c2.set_title(f"(c2) Risk-Aware Target $P^\\star_{{x,64}}$\n(seq={rep_state['seq']}, $d_{{\\min}}$={rep_state['d_min_m']:.1f}m)")
        ax_c2.set_xlabel("$a_{\\mathrm{lat}}$ (Left < 0, Right > 0)")
        plt.colorbar(sc, ax=ax_c2, label="Predicted $U_{40}$")

        ax_c3 = fig.add_subplot(gs[2, 2])
        ax_c3.hist2d(s_rb[:, 0], s_rb[:, 1], bins=36, range=[[-1, 1], [-1, 1]], cmap="Blues", density=True)
        ax_c3.axvline(0.0, color="#666666", ls=":", lw=1.0)
        ax_c3.set_title(f"(c3) RBFlow Updated Flow (4096 samples)\nSW1={rep_state['sw1_rb']:.3f}, MMD²={rep_state['mmd_rb']:.4f}")
        ax_c3.set_xlabel("$a_{\\mathrm{lat}}$ (Left < 0, Right > 0)")

    png_path = out_dir / "fig9_real_vehicle_rbflow.png"
    pdf_path = out_dir / "fig9_real_vehicle_rbflow.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[Plot] Saved Fig. 9: {png_path} and {pdf_path}")


def write_table_viii(summary: Dict, out_dir: Path) -> None:
    cl = summary["candidate_layer"]
    gl = summary["generated_layer"]
    md_lines = [
        f"# Real-Vehicle Static Obstacle Avoidance — Table VIII Metrics ({summary['num_conflict_states']} conflict states, {summary['independent_samples_per_state']} independent samples)\n",
        "## A. Candidate-Level Reweighting (N = 64 fixed candidates)",
        "| Method | Weighted Pred. Risk $U_{40}$ ↓ | Weighted Emp. Hazard (%) ↓ | Lowest-Risk Quartile Mass (%) ↑ | Weighted Utility $Q$ ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in cl.items():
        md_lines.append(
            f"| {k} | {v['pred_risk']:.4f} | {100*v['emp_haz']:.2f}% | {100*v['low_q_mass']:.2f}% | {v['q_util']:.4f} |"
        )
    md_lines += [
        "\n## B. Generated Flow Distribution (4,096 independent samples)",
        "| Method | SW1 to $P^\\star$ ↓ | MMD² to $P^\\star$ ↓ | Generated Pred. Risk $U_{40}$ ↓ | Generated Emp. Hazard (%) ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in gl.items():
        md_lines.append(
            f"| {k} | {v['sw1']:.4f} | {v['mmd2']:.5f} | {v['pred_risk']:.4f} | {100*v['emp_haz']:.2f}% |"
        )
    md_lines += [
        "\n## C. Closed-Loop Real-Vehicle Summary",
        "| Controller | Frames | Min Clearance $d_{\\min}$ (m) ↑ | Mean $U_{40}$ ↓ | Max $U_{40}$ ↓ | Takeover / Collision |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for key, label in [("old_flow", "Old Flow ($\\beta=0$)"), ("rbflow", "RBFlow (Risk + Endpoint-MMD)")]:
        c = summary["closed_loop"][key]
        md_lines.append(
            f"| {label} | {c['frames']} | {c['min_clearance_m']:.2f} | {c['mean_risk_U40']:.4f} | {c['max_risk_U40']:.4f} | {'Yes' if c['takeover_or_collision'] else 'No (Safe)'} |"
        )
    (out_dir / "table_viii_real_vehicle.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Compact IEEE LaTeX table ready to paste
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Real-Vehicle Static Obstacle Avoidance: Candidate Reweighting ($N=64$) and Independent Generated Flow ($4096$ Samples)}",
        r"\label{tab:real_vehicle_rbflow}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Candidate Target ($N=64$)} & $\mathbb{E}[U_{40}]\downarrow$ & Emp. Haz. (\%)$\downarrow$ & Low-Q Mass (\%)$\uparrow$ & $\mathbb{E}[Q]\uparrow$ \\",
        r"\midrule",
    ]
    for k, v in cl.items():
        tex_lines.append(
            f"{k} & {v['pred_risk']:.4f} & {100*v['emp_haz']:.2f} & {100*v['low_q_mass']:.2f} & {v['q_util']:.3f} \\\\"
        )
    tex_lines += [
        r"\midrule",
        r"\textbf{Generated Flow ($4096$)} & SW1$\downarrow$ & MMD$^2\downarrow$ & Gen. $U_{40}\downarrow$ & Gen. Haz. (\%)$\downarrow$ \\",
        r"\midrule",
    ]
    for k, v in gl.items():
        tex_lines.append(
            f"{k} & {v['sw1']:.4f} & {v['mmd2']:.4f} & {v['pred_risk']:.4f} & {100*v['emp_haz']:.2f} \\\\"
        )
    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "table_viii_real_vehicle.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    (out_dir / "table_viii_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Table] Saved Table VIII markdown, LaTeX, and JSON in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate paper Fig. 9 and Table VIII from real-vehicle logs")
    parser.add_argument("--old-dir", type=str, default="")
    parser.add_argument("--rbflow-dir", type=str, default="")
    parser.add_argument("--demo-offline", action="store_true", help="Run offline closed-loop replay demo & generate sample Fig. 9 + Table VIII")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_DIR / "sample_paper_outputs"))
    parser.add_argument("--risk-ckpt", type=str, default=str(DEFAULT_DIR / "checkpoints/real_static_risk_head.pt"))
    parser.add_argument("--flow-ckpt", type=str, default=str(DEFAULT_DIR / "checkpoints/old_flow.pt"))
    parser.add_argument("--n-samples", type=int, default=4096)
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(4)
    risk_model, _ = load_risk_checkpoint(args.risk_ckpt, device="cpu")
    old_flow, geom, _ = load_flow_checkpoint(args.flow_ckpt, device="cpu")
    ctrl = OnlineRBFlowController(old_flow, risk_model, geom, device="cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo_offline:
        demo_root = out_dir / "demo_logs"
        old_dir = simulate_demo_episode(ctrl, "old_flow", geom, demo_root / "old_flow_run")
        rb_dir = simulate_demo_episode(ctrl, "rbflow", geom, demo_root / "rbflow_run")
    else:
        if not args.old_dir or not args.rbflow_dir:
            raise SystemExit("Provide --old-dir and --rbflow-dir, or pass --demo-offline")
        old_dir, rb_dir = Path(args.old_dir), Path(args.rbflow_dir)

    old_frames = load_jsonl(old_dir / "frames.jsonl")
    rb_frames = load_jsonl(rb_dir / "frames.jsonl")
    summary, rep_state = evaluate_table_viii(ctrl, rb_frames, old_frames, geom, n_indep=args.n_samples)
    render_fig9(old_frames, rb_frames, rep_state, out_dir)
    write_table_viii(summary, out_dir)
    print(f"[Done] Generated Fig. 9 + Table VIII in {time.perf_counter() - t0:.2f}s")
    print((out_dir / "table_viii_real_vehicle.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
