#!/usr/bin/env python3
"""5-Second Post-Field Paper Plot & Table VIII Generator for 2026-11-25 Dynamic RBFlow.

Works identically on real Kaiyi Orin `field_logs/<run>/frames.jsonl` AND offline
closed-loop verification logs. Produces publication-grade IEEE-style PDF + PNG plots:
  1. `fig_dynamic_spatiotemporal.pdf/.png`:
       (a) World-ENU bird's-eye trajectories (`Old Flow` vs `RBFlow`) + dynamic actor
           spatiotemporal positions & safety clearance envelopes.
       (b) Temporal survival risk $U_{40}(t)$ (5 canonical probe actions evaluated offline
           from saved `obs_386`, plus executed `Old Flow` vs `RBFlow` risk) & tracker
           estimated lateral speed $v_d(t)$ / `moving_conf`.
       (c) Peak-conflict action-space transport (`Old Flow` 64 candidates -> $P^*$ -> `Updated Flow`).
  2. `fig_dynamic_control.pdf/.png`:
       4-panel vehicle control response: speed tracking (`v_ego` vs `v_target`),
       lateral offset `N(t)`, steering angle, and physical clearance `d_min(t)` + latency.
  3. `table_viii_dynamic_offline.json` & `.md`:
       Full offline Table VIII benchmark on real logged conflict frames `obs_386`
       (Uniform, Q-only, Risk-mismatch, Weighted-CFM, RBFlow Endpoint-MMD at both
       64-candidate and 4,096-independent-sample levels!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models_dynamic import (
    OnlineDynamicRBFlowController,
    RealCarGeometry,
    load_flow_checkpoint,
    load_risk_checkpoint,
    nominal_task_utility,
    sliced_wasserstein_1_2d,
)

DEFAULT_DIR = Path(__file__).resolve().parent


def setup_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_frames(jsonl_path: Path) -> List[Dict]:
    frames = []
    with jsonl_path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return frames


def compute_table_viii_on_frames(
    controller: OnlineDynamicRBFlowController,
    frames: List[Dict],
    max_conflict_frames: int = 24,
) -> Dict[str, Dict[str, float]]:
    """Evaluate 64-candidate & 4,096-sample Table VIII baselines on logged real conflict `obs_386`."""
    # Select high-risk conflict frames where Old Flow has U_40 > 0.45
    conflicts = [f for f in frames if f.get("risk_old_U40", 0.0) >= 0.45 and "obs_386" in f]
    if not conflicts:
        conflicts = [f for f in frames if "obs_386" in f][:max_conflict_frames]
    if len(conflicts) > max_conflict_frames:
        idxs = np.linspace(0, len(conflicts) - 1, max_conflict_frames, dtype=int)
        conflicts = [conflicts[int(i)] for i in idxs]

    methods = ["old_flow_uniform", "q_only", "risk_mismatch", "weighted_cfm", "rbflow_mmd"]
    accum = {m: {"sw1_64": [], "sw1_4096": [], "risk_4096": [], "q_4096": []} for m in methods}

    def _fit_weighted_cfm_head(obs_t: torch.Tensor, target_acts: np.ndarray, weights: np.ndarray, steps: int = 16, lr: float = 0.030):
        """Genuine 16-step Weighted Conditional Flow Matching on flow output head `(fc3.weight, fc3.bias)`."""
        flow = controller.old_flow
        feat_1 = flow.extract_obs_feat(obs_t).detach()
        base_p = controller.base_params
        w = base_p[-2].clone().requires_grad_(True)
        b = base_p[-1].clone().requires_grad_(True)
        opt = torch.optim.Adam([w, b], lr=lr)
        x1_atanh = torch.atanh(torch.as_tensor(target_acts, dtype=torch.float32, device=controller.device).clamp(-0.985, 0.985))
        wt = torch.as_tensor(weights, dtype=torch.float32, device=controller.device)
        wt = wt / wt.sum().clamp(min=1e-12)
        n = len(x1_atanh)
        feat_n = feat_1.expand(n, -1)
        gen = torch.Generator(device=controller.device).manual_seed(0)
        for _ in range(steps):
            z0 = torch.randn((n, 2), generator=gen, device=controller.device)
            t = torch.rand((n, 1), generator=gen, device=controller.device)
            zt = (1.0 - t) * z0 + t * x1_atanh
            v_tgt = x1_atanh - z0
            # Forward through frozen fc1/fc2 + trainable fc3
            inp = torch.cat([feat_n, zt, t], dim=-1)
            h = torch.nn.functional.silu(torch.nn.functional.layer_norm(
                torch.nn.functional.linear(inp, base_p[0], base_p[1]), (flow.cfg.hidden,)))
            h = torch.nn.functional.silu(torch.nn.functional.layer_norm(
                torch.nn.functional.linear(h, base_p[2], base_p[3]), (flow.cfg.hidden,)))
            v_pred = torch.nn.functional.linear(h, w, b)
            per_sample = ((v_pred - v_tgt) ** 2).mean(dim=-1)
            loss = (wt * per_sample).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w, b], 3.0)
            opt.step()
        return (w.detach().clone(), b.detach().clone())

    for idx, f in enumerate(conflicts):
        obs = np.asarray(f["obs_386"], dtype=np.float32)
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(controller.device)
        res = controller.step(obs, mode="rbflow", return_particles=True)
        old_cands = res["old_particles"]
        p_star = res["p_star"]
        upd_cands = res["updated_particles"]
        upd_head = res["updated_head_params"]

        # Independent 4,096 samples from Old Flow and RBFlow Updated Flow (Endpoint-MMD)
        old_4096 = controller.sample_independent(obs, n_samples=4096, head_params=None, seed=idx)
        rb_4096 = controller.sample_independent(obs, n_samples=4096, head_params=upd_head, seed=idx)

        # Genuine 16-step head updates for Q-only, Risk-Action Mismatch, and Weighted-CFM
        q_t = torch.from_numpy(res["candidates_q"])
        r_t = torch.from_numpy(res["candidates_risk"])
        w_q = torch.softmax((q_t - q_t.max()) / controller.eta, dim=0).numpy()
        w_mis = torch.softmax((q_t + 8.0 * r_t - (q_t + 8.0 * r_t).max()) / controller.eta, dim=0).numpy()

        wcfm_head = _fit_weighted_cfm_head(obs_t, old_cands, p_star, steps=controller.mmd_steps, lr=controller.mmd_lr)
        q_head = _fit_weighted_cfm_head(obs_t, old_cands, w_q, steps=controller.mmd_steps, lr=controller.mmd_lr)
        mis_head = _fit_weighted_cfm_head(obs_t, old_cands, w_mis, steps=controller.mmd_steps, lr=controller.mmd_lr)

        wcfm_4096 = controller.sample_independent(obs, n_samples=4096, head_params=wcfm_head, seed=idx)
        q_4096 = controller.sample_independent(obs, n_samples=4096, head_params=q_head, seed=idx)
        mis_4096 = controller.sample_independent(obs, n_samples=4096, head_params=mis_head, seed=idx)

        with torch.no_grad():
            feat = controller.risk_head.encode_obs(obs_t)
            flow_feat_n = controller.old_flow.extract_obs_feat(obs_t).expand(controller.n_candidates, -1)
            wcfm_64 = controller.old_flow.forward_from_feat(flow_feat_n, controller.z0, controller.base_params[:4] + wcfm_head).cpu().numpy()
            q_64 = controller.old_flow.forward_from_feat(flow_feat_n, controller.z0, controller.base_params[:4] + q_head).cpu().numpy()
            mis_64 = controller.old_flow.forward_from_feat(flow_feat_n, controller.z0, controller.base_params[:4] + mis_head).cpu().numpy()

            def eval_cloud(cloud_4096: np.ndarray, cloud_64: np.ndarray, key: str):
                c_t = torch.from_numpy(cloud_4096.astype(np.float32)).to(controller.device)
                ro = controller.risk_head.predict_risk_from_feat(feat, c_t, kappa=controller.kappa)
                qv = nominal_task_utility(c_t, controller.geom)
                accum[key]["sw1_64"].append(sliced_wasserstein_1_2d(cloud_64, old_cands, p_star, n_projections=32, seed=idx))
                accum[key]["sw1_4096"].append(sliced_wasserstein_1_2d(cloud_4096, old_cands, p_star, n_projections=32, seed=idx))
                accum[key]["risk_4096"].append(float(ro["terminal_risk"].mean().item()))
                accum[key]["q_4096"].append(float(qv.mean().item()))

            eval_cloud(old_4096, old_cands, "old_flow_uniform")
            eval_cloud(q_4096, q_64, "q_only")
            eval_cloud(mis_4096, mis_64, "risk_mismatch")
            eval_cloud(wcfm_4096, wcfm_64, "weighted_cfm")
            eval_cloud(rb_4096, upd_cands, "rbflow_mmd")

    summary: Dict[str, Dict[str, float]] = {"n_conflict_frames": {"count": len(conflicts)}}
    for m in methods:
        summary[m] = {
            k: round(float(np.mean(v)), 4) if v else float("nan") for k, v in accum[m].items()
        }
    return summary


def plot_figures(
    rb_frames: List[Dict],
    old_frames: Optional[List[Dict]],
    controller: OnlineDynamicRBFlowController,
    out_dir: Path,
    title_prefix: str = "Real-Vehicle Dynamic Avoidance (1125)",
) -> None:
    setup_ieee_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = rb_frames[0]["timestamp"]
    t_rb = np.array([f["timestamp"] - t0 for f in rb_frames])
    x_rb = np.array([f["pose"]["x"] for f in rb_frames])
    y_rb = np.array([f["pose"]["y"] for f in rb_frames])
    v_rb = np.array([f["v_ego"] for f in rb_frames])
    vt_rb = np.array([f["target_speed_mps"] for f in rb_frames])
    st_rb = np.array([f["actual_steering_deg"] for f in rb_frames])
    dm_rb = np.array([f["d_min_m"] for f in rb_frames])
    ms_rb = np.array([f["solve_ms"] for f in rb_frames])
    r_old_rb = np.array([f["risk_old_U40"] for f in rb_frames])
    r_upd_rb = np.array([f["risk_updated_U40"] for f in rb_frames])

    # Offline 5-probe curves from logged obs_386
    probe_straight, probe_left, probe_brake = [], [], []
    vd_top, mconf_top = [], []
    for f in rb_frames:
        obs = np.asarray(f["obs_386"], dtype=np.float32)
        pc = controller.evaluate_probe_curves(obs)
        probe_straight.append(pc["straight"][-1])
        probe_left.append(pc["left_bypass"][-1])
        probe_brake.append(pc["brake"][-1])
        trks = f.get("tracked_obstacles", [])
        if trks:
            vd_top.append(trks[0]["v_d"])
            mconf_top.append(trks[0]["moving_conf"])
        else:
            vd_top.append(0.0)
            mconf_top.append(0.0)

    # Peak conflict frame (maximum risk reduction delta = r_old - r_upd)
    peak_i = int(np.argmax(r_old_rb - r_upd_rb))
    pf = rb_frames[peak_i]

    # ---------- FIGURE 1: Spatiotemporal Analysis (3 panels) ----------
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), constrained_layout=True)

    # (a) Bird's-eye ENU trajectory
    ax = axes[0]
    ax.axhspan(-1.1, 3.8, color="#f4f6f8", zorder=0)
    ax.axhline(0.0, color="#888888", ls="--", lw=0.9, label="Nominal lane center")
    ax.axhline(-1.0, color="#c0392b", ls=":", lw=0.9, label="Right curb limit")
    ax.axhline(3.65, color="#7f8c8d", ls=":", lw=0.9)
    if old_frames:
        x_old = np.array([f["pose"]["x"] for f in old_frames])
        y_old = np.array([f["pose"]["y"] for f in old_frames])
        ax.plot(x_old, y_old, color="#d62728", ls="--", lw=1.7, label="Old Flow ($\\beta=0$)")
    ax.plot(x_rb, y_rb, color="#1f77b4", lw=2.1, label="RBFlow ($\\beta=18$)")
    ax.scatter([x_rb[peak_i]], [y_rb[peak_i]], color="#ff7f0e", s=45, zorder=6, label=f"Peak conflict ($t={t_rb[peak_i]:.1f}$s)")

    # Overlay actor trajectory if present (or top tracked obstacles converted to ENU)
    if "actors" in rb_frames[0]:
        actor_tracks: Dict[str, Tuple[List[float], List[float], float]] = {}
        for f in rb_frames:
            for a in f["actors"]:
                nm = a["name"]
                if nm not in actor_tracks:
                    actor_tracks[nm] = ([], [], a["r"])
                actor_tracks[nm][0].append(a["e"])
                actor_tracks[nm][1].append(a["n"])
        for nm, (ae, an, ar) in actor_tracks.items():
            ax.plot(ae, an, color="#2ca02c", lw=1.4, ls="-.", alpha=0.85)
            ax.scatter(ae[::12], an[::12], color="#2ca02c", s=18, alpha=0.75)
            circ = plt.Circle((ae[peak_i], an[peak_i]), ar, color="#2ca02c", alpha=0.35, ec="#1b5e20", lw=1.0)
            ax.add_patch(circ)
            ax.annotate(nm, (ae[peak_i] + 0.4, an[peak_i] - 0.55), fontsize=6.8, color="#1b5e20")
    ax.set_title("(a) Bird's-Eye Closed-Loop Trajectory")
    ax.set_xlabel("East $X$ (m)")
    ax.set_ylabel("North $Y$ (m, left +)")
    ax.set_ylim(-4.0, 4.3)
    ax.grid(True)
    ax.legend(loc="upper left", framealpha=0.88, fontsize=6.8)

    # (b) Temporal survival risk U_40 + tracker velocity
    ax = axes[1]
    ax.plot(t_rb, probe_straight, color="#d62728", ls=":", lw=1.3, label="Probe: Straight")
    ax.plot(t_rb, probe_left, color="#2ca02c", ls="--", lw=1.3, label="Probe: Left Bypass")
    ax.plot(t_rb, probe_brake, color="#7f7f7f", ls="-.", lw=1.2, label="Probe: Brake")
    ax.plot(t_rb, r_old_rb, color="#e67e22", lw=1.5, alpha=0.85, label="Old Flow $U_{40}$")
    ax.plot(t_rb, r_upd_rb, color="#1f77b4", lw=2.0, label="RBFlow $U_{40}$")
    ax.axvline(t_rb[peak_i], color="#ff7f0e", ls=":", lw=1.0)
    ax.set_title("(b) Spatiotemporal Survival Risk $U_{40}(t)$")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("4.0-s Risk $U_{40}$")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True)
    ax.legend(loc="upper right", framealpha=0.88, fontsize=6.5)

    # (c) Peak-conflict 2D action particle transport
    ax = axes[2]
    c_old = np.asarray(pf["old_flow_particles"])
    c_upd = np.asarray(pf["updated_flow_particles"])
    c_r = np.asarray(pf["candidates_risk_U40"])
    sc = ax.scatter(c_old[:, 0], c_old[:, 1], c=c_r, cmap="RdYlGn_r", vmin=0.0, vmax=1.0,
                    s=24, alpha=0.55, edgecolors="k", linewidths=0.3, label="Old Flow 64 cands")
    ax.scatter(c_upd[:, 0], c_upd[:, 1], color="#1f77b4", s=26, marker="^", alpha=0.90,
               edgecolors="white", linewidths=0.3, label="Updated Flow (MMD)")
    ax.scatter([pf["exec_action"][0]], [pf["exec_action"][1]], color="#003f88", s=85, marker="*",
               zorder=8, label="Executed $a_t$")
    cb = fig.colorbar(sc, ax=ax, fraction=0.055, pad=0.02)
    cb.set_label("$U_{40}$", fontsize=7.5)
    ax.set_title(f"(c) Online Transport ($t={t_rb[peak_i]:.1f}$s, MMD$^2$: {pf['mmd_before']:.3f}$\\to${pf['mmd_after']:.3f})")
    ax.set_xlabel("Lateral Action $a_{\\mathrm{lat}}$ (left $-$)")
    ax.set_ylabel("Longitudinal Action $a_{\\mathrm{lon}}$ (brake $-$)")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True)
    ax.legend(loc="lower right", framealpha=0.88, fontsize=6.5)

    fig.suptitle(title_prefix, fontsize=9.8, fontweight="bold")
    fig.savefig(out_dir / "fig_dynamic_spatiotemporal.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_dynamic_spatiotemporal.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- FIGURE 2: Vehicle Control & Tracking Response (2x2) ----------
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.4), sharex=True, constrained_layout=True)

    axes[0, 0].plot(t_rb, vt_rb, color="#ff7f0e", ls="--", lw=1.4, label="Target speed $v_{\\mathrm{cmd}}$")
    axes[0, 0].plot(t_rb, v_rb, color="#1f77b4", lw=1.9, label="Actual speed $v_{\\mathrm{ego}}$")
    axes[0, 0].set_ylabel("Speed (m/s)")
    axes[0, 0].set_title("(a) Longitudinal Yield & Recovery")
    axes[0, 0].grid(True)
    axes[0, 0].legend(fontsize=7.2)

    axes[0, 1].plot(t_rb, y_rb, color="#1f77b4", lw=1.9, label="Ego lateral $Y$ (left +)")
    axes[0, 1].plot(t_rb, -np.array([f["lateral_target_m"] for f in rb_frames]), color="#2ca02c", ls="--", lw=1.3, label="Target offset $-d_{\\mathrm{tgt}}$")
    axes[0, 1].axhline(0.0, color="#888888", ls=":", lw=0.8)
    axes[0, 1].set_ylabel("Lateral Offset (m)")
    axes[0, 1].set_title("(b) Lateral Avoidance & Return")
    axes[0, 1].grid(True)
    axes[0, 1].legend(fontsize=7.2)

    ax_st = axes[1, 0]
    ax_st.plot(t_rb, st_rb, color="#9467bd", lw=1.6, label="Steering angle (deg)")
    ax_st.set_xlabel("Time $t$ (s)")
    ax_st.set_ylabel("Steering (deg)")
    ax_st.set_title("(c) Steering Angle & Tracked $v_d$")
    ax_st.grid(True)
    ax_vd = ax_st.twinx()
    ax_vd.plot(t_rb, vd_top, color="#2ca02c", ls="--", lw=1.3, label="Top track $v_d$ (m/s)")
    ax_vd.set_ylabel("Tracked $v_d$ (m/s)", color="#2ca02c")
    ax_st.legend(loc="upper left", fontsize=7.0)
    ax_vd.legend(loc="upper right", fontsize=7.0)

    ax_cl = axes[1, 1]
    ax_cl.plot(t_rb, dm_rb, color="#d62728", lw=1.8, label="Min obstacle distance $d_{\\min}$")
    ax_cl.axhline(1.2, color="#d62728", ls=":", lw=0.9, label="Safety margin")
    ax_cl.set_xlabel("Time $t$ (s)")
    ax_cl.set_ylabel("Distance $d_{\\min}$ (m)")
    ax_cl.set_title(f"(d) Clearance & Solve Latency (med={np.median(ms_rb):.1f} ms)")
    ax_cl.set_ylim(0.0, min(25.0, float(np.percentile(dm_rb, 95)) + 3.0))
    ax_cl.grid(True)
    ax_ms = ax_cl.twinx()
    ax_ms.plot(t_rb, ms_rb, color="#7f7f7f", alpha=0.65, lw=1.0, label="Solve time (ms)")
    ax_ms.set_ylabel("Solve (ms)", color="#555555")
    ax_cl.legend(loc="upper left", fontsize=7.0)
    ax_ms.legend(loc="upper right", fontsize=7.0)

    fig.suptitle(f"{title_prefix} — Control & Tracking Response", fontsize=9.8, fontweight="bold")
    fig.savefig(out_dir / "fig_dynamic_control.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_dynamic_control.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-second offline plotter & Table VIII evaluator (1125)")
    parser.add_argument("--rbflow-jsonl", required=True, help="Path to RBFlow frames.jsonl")
    parser.add_argument("--oldflow-jsonl", default="", help="Optional paired Old Flow frames.jsonl")
    parser.add_argument("--risk-ckpt", default=str(DEFAULT_DIR / "checkpoints/real_dynamic_risk_head.pt"))
    parser.add_argument("--flow-ckpt", default=str(DEFAULT_DIR / "checkpoints/old_flow.pt"))
    parser.add_argument("--out-dir", default=str(DEFAULT_DIR / "paper_outputs_1125"))
    parser.add_argument("--title", default="Kaiyi Real-Car Unified Dynamic Avoidance (1125)")
    parser.add_argument("--beta", type=float, default=18.0)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(4)

    risk_model, _ = load_risk_checkpoint(args.risk_ckpt, device="cpu")
    old_flow, geom, _ = load_flow_checkpoint(args.flow_ckpt, device="cpu")
    ctrl = OnlineDynamicRBFlowController(old_flow, risk_model, geom, device="cpu", beta=args.beta, use_cuda_graph=False)

    rb_frames = load_frames(Path(args.rbflow_jsonl))
    old_frames = load_frames(Path(args.oldflow_jsonl)) if args.oldflow_jsonl else None
    out_dir = Path(args.out_dir)

    plot_figures(rb_frames, old_frames, ctrl, out_dir, title_prefix=args.title)
    tbl = compute_table_viii_on_frames(ctrl, rb_frames)
    (out_dir / "table_viii_dynamic_offline.json").write_text(json.dumps(tbl, indent=2) + "\n")

    md_lines = [
        "# Offline Table VIII Benchmark on Logged 386-D Real Conflict States",
        "",
        f"Conflict frames evaluated: **{tbl['n_conflict_frames']['count']}**",
        "",
        "| Method | SW1 (64 cands) ↓ | SW1 (4,096 ind.) ↓ | Mean $U_{40}$ (4,096) ↓ | Mean $Q$ (4,096) ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "old_flow_uniform": "Old Flow (Uniform, $\\beta=0$)",
        "q_only": "Q-only ($\\beta=0$)",
        "risk_mismatch": "Risk-Action Mismatch",
        "weighted_cfm": "Weighted-CFM",
        "rbflow_mmd": "**RBFlow (Endpoint-MMD)**",
    }
    for key, label in labels.items():
        m = tbl[key]
        md_lines.append(
            f"| {label} | {m['sw1_64']:.4f} | {m['sw1_4096']:.4f} | {m['risk_4096']:.4f} | {m['q_4096']:.4f} |"
        )
    (out_dir / "table_viii_dynamic_offline.md").write_text("\n".join(md_lines) + "\n")
    print(f"[DONE] Saved plots & Table VIII -> {out_dir}")


if __name__ == "__main__":
    main()
