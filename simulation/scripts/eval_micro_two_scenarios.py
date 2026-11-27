"""Step 4B (Section III-B): End-to-End 4-Stage Microscopic Mechanism Verification on Two Scenarios.

Runs on the newly trained unified 312d RBFlow model across two closed-loop conflict parent states:
  - Scenario 1: Tight Dynamic Cut-in OOD (`cut_in`, TEST_OOD — directly echoing Section III-A)
  - Scenario 2: Near-Distance Braking / Yield-Recovery (`follow_brake` / `yield_recover`)

On the EXACT SAME state and checkpoint, executes and plots all 4 causal stages:
  Stage 1: Multi-horizon survival curves F_hat_h(x, a_k) (+/- 1 SD across M=5 heads) vs 32-rollout
           empirical GT step hazard & classical surrogates (TTC, THW, PF, RAC) -> New Table IV
  Stage 2: 64-candidate target probability reallocation P*_x,N (Safe-Q25 & 2-s hazard shift)
  Stage 3: Continuous Flow transfer (Old Flow -> Constrained Endpoint-MMD Updated Flow, 4,096 samples KDE & SW1)
  Stage 4: Realized 2.0-s MetaDrive closed-loop replay of 256 independent Generated Flow actions from
           Old Flow, Q-only Update, W-CFM Update, and RBFlow Updated Flow (realized 2-s hazard, return,
           and minimum clearance kinematics d_min(t)).

Outputs:
  - eval_results/micro_two_scenarios_audit.json
  - eval_results/table4_micro_case_scores.tex
  - figures/fig6_two_scenarios_four_stage.pdf
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import math
import os
import sys
import time
import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.patches import FancyBboxPatch, Rectangle

for fp in font_manager.findSystemFonts(["/usr/share/fonts/truetype/msttcorefonts"]):
    font_manager.fontManager.addfont(fp)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "font.size": 6.8,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.2,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.6,
    "figure.dpi": 450,
    "savefig.dpi": 450,
})

BLUE_KDE = LinearSegmentedColormap.from_list(
    "tie_kde", ["#F8FAFC", "#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8", "#1E3A8A"]
)
RISK_CMAP = LinearSegmentedColormap.from_list(
    "tie_risk", ["#0F766E", "#14B8A6", "#FBBF24", "#F97316", "#DC2626", "#7F1D1D"]
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "code/risk_eval"))

from mechanism_common import (
    PAPER_FAMILIES,
    action_preview_frame,
    compute_sw1_one,
    compute_target_weights_for_state,
    load_locked_beta,
    tie_fair_safe_q25_indicator,
    verify_git_clean_and_sha,
)


def fixed_kde_2d(samples: np.ndarray, weights: np.ndarray, grid_pts: np.ndarray, bw: float = 0.09) -> np.ndarray:
    diff = grid_pts[:, None, :] - samples[None, :, :]
    d2 = np.sum(diff ** 2, axis=-1)
    kern = np.exp(-0.5 * d2 / (bw ** 2)) / (2.0 * np.pi * (bw ** 2))
    return kern @ weights


def _collect_conflict_candidates_worker(task: dict) -> list[dict]:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    rbflow_root = Path(task["rbflow_root"])
    sys.path[:0] = [str(rbflow_root), str(rbflow_root / "scenarios")]
    from task_scenarios_v1.environment import TaskEnvConfig, TaskRoadEnv
    from toydrive.collect import key_for
    from toydrive.config import Algorithm
    from toydrive.storage import load_state
    from toydrive import kernels as K
    import jax

    state, _ = load_state(Path(task["state_path"]))
    cfg = Algorithm(**task["alg_cfg"])
    env = TaskRoadEnv(TaskEnvConfig(**task["env_cfg"]))
    act_fn = jax.jit(lambda x, z: K.c.flow(state["actor"], x, z, cfg))

    candidates = []
    try:
        for sc in task["scenes"]:
            obs, _ = env.reset(sc)
            geom = env.geometry()
            prefix_actions = []
            for step in range(min(150, env.cfg.max_steps)):
                fr = env.frame()
                if step >= 6 and fr["obstacles"]:
                    ego_p = np.asarray(fr["ego"]["position"], float)
                    ego_l = float(fr["ego"]["length"])
                    gaps = [
                        float(np.linalg.norm(np.asarray(ob["position"], float) - ego_p)) - 0.5 * (ego_l + float(ob["length"]))
                        for ob in fr["obstacles"]
                    ]
                    min_gap = min(gaps)
                    if 1.2 <= min_gap <= 14.5:
                        candidates.append({
                            "scenario_id": sc["scenario_id"],
                            "family": sc["family"],
                            "role": sc["role"],
                            "scene": sc,
                            "prefix_steps": step,
                            "prefix_actions": list(prefix_actions),
                            "parent_x": obs.copy().tolist(),
                            "parent_frame": fr,
                            "geometry": geom,
                            "min_bumper_gap_m": min_gap,
                        })
                k = key_for(cfg.seed, 74019, sc["scene_seed"], step)
                z = jax.random.normal(k, (1, 2))
                a = np.asarray(act_fn(obs[None], z), dtype=np.float32)[0]
                obs, _, term, trunc, _ = env.step(a)
                prefix_actions.append(a.tolist())
                if term or trunc:
                    break
    finally:
        env.close()
    return candidates


def _eval_actions_2s_worker(task: dict) -> list[dict]:
    """Evaluate a batch of first actions (each across M_cont continuations for H=40 steps = 2.0s)."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    rbflow_root = Path(task["rbflow_root"])
    sys.path[:0] = [str(rbflow_root), str(rbflow_root / "scenarios")]
    from task_scenarios_v1.environment import TaskEnvConfig, TaskRoadEnv
    from toydrive.collect import key_for
    from toydrive.config import Algorithm
    from toydrive.storage import load_state
    from toydrive import kernels as K
    import jax

    state, _ = load_state(Path(task["state_path"]))
    cfg = Algorithm(**task["alg_cfg"])
    env = TaskRoadEnv(TaskEnvConfig(**task["env_cfg"]))
    act_fn = jax.jit(lambda x, z: K.c.flow(state["actor"], x, z, cfg))

    parent = task["parent"]
    parent_x = np.asarray(parent["parent_x"], dtype=np.float32)
    n_cont = int(task["n_continuations"])
    gamma = float(cfg.gamma)
    record_trace = bool(task.get("record_trace", False))

    results = []
    try:
        for item in task["items"]:
            a_idx = int(item["idx"])
            a0 = np.asarray(item["action"], dtype=np.float32)
            step_haz_counts = np.zeros(40, dtype=np.float64)
            unsafe_flags = []
            col_flags = []
            off_flags = []
            returns_2s = []
            min_gaps_trace = []
            speeds_trace = []
            xy_traces = []

            for m in range(n_cont):
                obs, _ = env.reset(parent["scene"])
                for pa in parent["prefix_actions"]:
                    obs, _, term, trunc, _ = env.step(np.asarray(pa, np.float32))
                    if term or trunc:
                        raise RuntimeError("Prefix terminated")
                if float(np.max(np.abs(obs - parent_x))) > 1e-3:
                    raise RuntimeError("Replay mismatch")

                cur_x = obs
                ret = 0.0
                disc = 1.0
                ev_step = None
                col_ev = False
                off_ev = False
                gaps_m = []
                spds_m = []
                xys_m = [env.frame()["ego"]["position"]]

                for h in range(1, 41):
                    if h == 1:
                        act = a0
                    else:
                        k = key_for(cfg.seed, 5500 + m, parent["scene"]["scene_seed"], h)
                        z = jax.random.normal(k, (1, 2))
                        act = np.asarray(act_fn(cur_x[None], z), dtype=np.float32)[0]
                    cur_x, rew, term, trunc, info = env.step(act)
                    ret += disc * float(rew)
                    disc *= gamma
                    fr = env.frame()
                    ego_p = np.asarray(fr["ego"]["position"], float)
                    ego_l = float(fr["ego"]["length"])
                    if fr["obstacles"]:
                        g = min(
                            float(np.linalg.norm(np.asarray(ob["position"], float) - ego_p)) - 0.5 * (ego_l + float(ob["length"]))
                            for ob in fr["obstacles"]
                        )
                    else:
                        g = 30.0
                    gaps_m.append(max(0.0, g))
                    spds_m.append(float(info["speed_mps"]))
                    if m == 0 and record_trace:
                        xys_m.append(fr["ego"]["position"])

                    if info["collision"] or info["out_of_road"]:
                        ev_step = h
                        col_ev = bool(info["collision"])
                        off_ev = bool(info["out_of_road"])
                        break
                    if term or trunc:
                        break

                if ev_step is not None:
                    step_haz_counts[ev_step - 1 :] += 1.0
                # Pad traces to 40 steps with terminal value for clean mean trajectory plotting
                while len(gaps_m) < 40:
                    gaps_m.append(gaps_m[-1] if gaps_m else 0.0)
                    spds_m.append(spds_m[-1] if spds_m else 0.0)
                unsafe_flags.append(int(ev_step is not None))
                col_flags.append(int(col_ev))
                off_flags.append(int(off_ev))
                returns_2s.append(ret)
                min_gaps_trace.append(gaps_m)
                speeds_trace.append(spds_m)
                if m == 0 and record_trace:
                    xy_traces = xys_m

            results.append({
                "idx": a_idx,
                "emp_haz_2s": float(np.mean(unsafe_flags)),
                "emp_col_2s": float(np.mean(col_flags)),
                "emp_off_2s": float(np.mean(off_flags)),
                "emp_ret_2s": float(np.mean(returns_2s)),
                "emp_cdf_40": (step_haz_counts / n_cont).tolist(),
                "mean_gap_40": np.mean(min_gaps_trace, axis=0).tolist() if record_trace else None,
                "mean_speed_40": np.mean(speeds_trace, axis=0).tolist() if record_trace else None,
                "xy_trace": xy_traces if record_trace else None,
            })
    finally:
        env.close()
    return results


def normalize_surrogates_four(raw_list: list[dict]) -> list[dict]:
    """Normalize unbounded PF / RAC across the scenario's candidate grid into [0, 1] for Table IV."""
    out = []
    pf_vals = np.array([d["PF"] for d in raw_list], dtype=np.float64)
    rac_vals = np.array([d["RAC_obs"] for d in raw_list], dtype=np.float64)
    pf_max = max(float(pf_vals.max()), 1.0)
    for d in raw_list:
        out.append({
            "TTC": float(np.clip(d["TTC"], 0.0, 1.0)),
            "THW": float(np.clip(d["THW"], 0.0, 1.0)),
            "PF": float(np.clip(d["PF"] / pf_max, 0.0, 1.0)),
            "RAC": float(np.clip(0.5 * d["RAC_obs"], 0.0, 1.0)),
        })
    return out


def render_table4_latex(case_results: list[dict]) -> str:
    lines = [
        r"\begin{table}[!t]",
        r"  \caption{Two-Second Action-Level Risk Comparison on Closed-Loop Conflict Scenarios 1 (Cut-In OOD) and 2 (Braking/Yielding)}",
        r"  \label{tab:exp_case_scores}",
        r"  \centering\scriptsize",
        r"  \setlength{\tabcolsep}{1.85pt}",
        r"  \renewcommand{\arraystretch}{1.06}",
        r"  \begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llcccccc@{}}",
        r"    \toprule",
        r"    Case & Candidate maneuver & GT & \textbf{Ours} & RAC & TTC & THW & PF\\",
        r"    \midrule",
    ]
    for c_idx, cr in enumerate(case_results):
        tag = f"Scen.\\ {c_idx + 1}"
        for m_idx, m in enumerate(cr["four_maneuvers"]):
            prefix = f"\\multirow{{4}}{{*}}{{{tag}}}" if m_idx == 0 else ""
            gt_s = f"\\textbf{{{m['gt_2s']:.2f}}}" if m_idx == 3 else f"{m['gt_2s']:.2f}"
            lines.append(
                f"    {prefix} & {m['latex_label']} & {gt_s} & \\textbf{{{m['ours_2s']:.2f}}} & "
                f"{m['RAC']:.2f} & {m['TTC']:.2f} & {m['THW']:.2f} & {m['PF']:.2f}\\\\"
            )
        if c_idx == 0:
            lines.append(r"    \midrule")
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"  \par\vspace{1.5pt}{\scriptsize GT denotes empirical 2.0-s hazard probability across 32 MetaDrive continuations; Ours reports unified in-loop calibrated $\widehat R_T(\mathbf{x},\mathbf{a}_i)=\widehat F_H(\mathbf{x},\mathbf{a}_i)$;}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def plot_fig6_four_stage(case_results: list[dict], out_pdf: Path):
    fig = plt.figure(figsize=(7.16, 3.68))
    xg = np.linspace(-1.0, 1.0, 91)
    xx_g, yy_g = np.meshgrid(xg, xg)
    pts_g = np.c_[xx_g.ravel(), yy_g.ravel()]

    row_ys = [0.555, 0.105]
    rh = 0.355
    col_xs = [0.055, 0.305, 0.545, 0.785]
    cw = 0.195

    for r_idx, cr in enumerate(case_results):
        ry = row_ys[r_idx]
        scen_short = "Scen. 1 (Cut-in OOD)" if r_idx == 0 else f"Scen. 2 ({cr['family_title']})"

        # Stage 1: Survival Curves F_hat_h vs Empirical GT Step Hazard
        ax1 = fig.add_axes([col_xs[0], ry, cw, rh])
        ts = np.arange(1, 41) * 0.05
        m_colors = ["#DC2626", "#D97706", "#7C3AED", "#0F766E"]
        for m_i, m in enumerate(cr["four_maneuvers"]):
            col = m_colors[m_i]
            mean_c = np.asarray(m["pred_mean_40"])
            sd_c = np.asarray(m["pred_sd_40"])
            gt_c = np.asarray(m["emp_cdf_40"])
            ax1.plot(ts, mean_c, color=col, lw=1.25, label=m["short_label"])
            ax1.fill_between(ts, np.clip(mean_c - sd_c, 0, 1), np.clip(mean_c + sd_c, 0, 1), color=col, alpha=0.12, lw=0)
            ax1.plot(ts, gt_c, color=col, ls="--", lw=0.85, alpha=0.85)
        ax1.set_xlim(0.0, 2.0)
        ax1.set_ylim(0.0, 1.04)
        if r_idx == 1:
            ax1.set_xlabel("Horizon $t$ (s)", labelpad=1.5)
        ax1.set_ylabel(f"{scen_short}\nCumul. hazard", labelpad=1.8)
        if r_idx == 0:
            ax1.set_title(r"① Survival $\widehat{F}_h$ vs. GT (dashed)", fontweight="bold", pad=3.5)
        ax1.grid(True, color="#E2E8F0", lw=0.4)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=4.9, borderpad=0.18, labelspacing=0.18)

        # Stage 2: 64-Candidate Target Reallocation P*_{x,N}
        ax2 = fig.add_axes([col_xs[1], ry, cw, rh])
        cand = np.asarray(cr["candidates_64"])
        p_rb = np.asarray(cr["p_rbflow_64"])
        r_emp = 100.0 * np.asarray(cr["emp_haz_64"])
        ax2.axhline(0.0, color="#94A3B8", ls="--", lw=0.55)
        ax2.axvline(0.0, color="#E2E8F0", ls=":", lw=0.5)
        ax2.scatter(cand[:, 0], cand[:, 1], s=320.0 / 64.0, facecolors="none", edgecolors="#64748B", linewidths=0.4)
        ax2.scatter(cand[:, 0], cand[:, 1], s=360.0 * p_rb, c=r_emp, cmap=RISK_CMAP, vmin=0, vmax=100, edgecolors="white", linewidths=0.25, zorder=3)
        ax2.set_xlim(-1.02, 1.02)
        ax2.set_ylim(-1.02, 1.02)
        ax2.set_xticks([-1, 0, 1])
        ax2.set_yticks([-1, 0, 1])
        if r_idx == 1:
            ax2.set_xlabel(r"Steering $a_{\mathrm{steer}}$", labelpad=1.5)
        ax2.set_ylabel(r"Longitudinal $a_{\mathrm{lon}}$", labelpad=1.0)
        if r_idx == 0:
            ax2.set_title(r"② Candidate $P_{\mathbf{x},N}^{\star}$ reallocation", fontweight="bold", pad=3.5)
        ax2.text(
            0.04, 0.95,
            f"Safe-Q25: {cr['cand_q_q25']:.0f}%$\\rightarrow${cr['cand_rb_q25']:.0f}%\nHaz: {cr['cand_q_haz']:.1f}%$\\rightarrow${cr['cand_rb_haz']:.1f}%",
            transform=ax2.transAxes, va="top", ha="left", fontsize=4.9,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", alpha=0.90, lw=0.4),
        )

        # Stage 3: Old Flow -> Updated Flow Continuous KDE Density Transfer
        ax3 = fig.add_axes([col_xs[2], ry, cw, rh])
        s_old = np.asarray(cr["samples_old_4096"])
        s_new = np.asarray(cr["samples_mmd_4096"])
        w_u = np.full(len(s_new), 1.0 / len(s_new))
        d_old = fixed_kde_2d(s_old, w_u, pts_g, bw=0.09).reshape(xx_g.shape)
        d_new = fixed_kde_2d(s_new, w_u, pts_g, bw=0.09).reshape(xx_g.shape)
        vmax = max(float(d_old.max()), float(d_new.max()))
        norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)
        ax3.pcolormesh(xg, xg, d_new, shading="auto", cmap=BLUE_KDE, norm=norm, rasterized=True)
        ax3.contour(xg, xg, d_old, levels=4, colors="#DC2626", linewidths=0.55, linestyles="--", alpha=0.75)
        ax3.axhline(0.0, color="#B45309", ls=":", lw=0.6)
        ax3.set_xlim(-1.0, 1.0)
        ax3.set_ylim(-1.0, 1.0)
        ax3.set_xticks([-1, 0, 1])
        ax3.set_yticks([-1, 0, 1])
        if r_idx == 1:
            ax3.set_xlabel(r"Steering $a_{\mathrm{steer}}$", labelpad=1.5)
        ax3.set_ylabel(r"Longitudinal $a_{\mathrm{lon}}$", labelpad=1.0)
        if r_idx == 0:
            ax3.set_title("③ Updated Flow KDE (Old: red --)", fontweight="bold", pad=3.5)
        ax3.text(
            0.04, 0.95,
            f"SW1: {cr['sw1_old']:.3f}$\\rightarrow${cr['sw1_mmd']:.3f}\n$R_+$: {cr['rplus_old']:.0f}%$\\rightarrow${cr['rplus_mmd']:.0f}%",
            transform=ax3.transAxes, va="top", ha="left", fontsize=4.9,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", alpha=0.90, lw=0.4),
        )

        # Stage 4: Realized 2.0-s Closed-Loop Replay of Generated Flow Samples
        ax4 = fig.add_axes([col_xs[3], ry, cw, rh])
        m_names = ["Old", "Q-only", "W-CFM", "RBFlow"]
        m_keys = ["Old", "Q_only", "W_CFM", "RBFlow"]
        haz_vals = [100.0 * cr["generated_2s"][k]["haz"] for k in m_keys]
        ret_vals = [cr["generated_2s"][k]["ret"] for k in m_keys]
        bars = ax4.bar(
            np.arange(4), haz_vals, width=0.56,
            color=["#94A3B8", "#CBD5E1", "#F59E0B", "#0F766E"],
            edgecolor="#1E293B", lw=0.45,
        )
        for bi, hv in enumerate(haz_vals):
            ax4.text(bi, hv + max(haz_vals) * 0.03 + 0.6, f"{hv:.1f}%", ha="center", va="bottom", fontsize=5.0, fontweight="bold" if bi == 3 else "normal")
        ax4.set_xticks(np.arange(4))
        ax4.set_xticklabels(m_names, fontsize=5.7)
        ax4.set_ylim(0.0, max(haz_vals) * 1.28 + 5.0)
        if r_idx == 1:
            ax4.set_xlabel("Generated Flow policy", labelpad=1.5)
        ax4.set_ylabel("Realized 2-s hazard (%)", labelpad=1.2)
        if r_idx == 0:
            ax4.set_title("④ Realized 2-s MetaDrive replay", fontweight="bold", pad=3.5)
        ax4.grid(axis="y", color="#E2E8F0", lw=0.4)
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)
        ax4.text(
            0.97, 0.95,
            f"2-s Return:\nOld {ret_vals[0]:.2f} $\\rightarrow$ Ours {ret_vals[3]:.2f}",
            transform=ax4.transAxes, va="top", ha="right", fontsize=4.8,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", alpha=0.90, lw=0.4),
        )

    cax1 = fig.add_axes([0.305, 0.022, 0.195, 0.018])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 100), cmap=RISK_CMAP), cax=cax1, orientation="horizontal", ticks=[0, 50, 100])
    cb1.ax.tick_params(labelsize=5.2, pad=0.6)
    cb1.set_label("Candidate 2-s hazard (%)", fontsize=5.5, labelpad=0.6)

    cax2 = fig.add_axes([0.545, 0.022, 0.195, 0.018])
    cb2 = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=BLUE_KDE), cax=cax2, orientation="horizontal", ticks=[0, 0.5, 1.0])
    cb2.ax.tick_params(labelsize=5.2, pad=0.6)
    cb2.set_label(r"Normalized Flow KDE ($\sqrt{\cdot}$)", fontsize=5.5, labelpad=0.6)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default=str(REPO_ROOT / "runs/main_1m"))
    p.add_argument("--seed", type=int, default=9109)
    p.add_argument("--ckpt-step", type=int, default=500000)
    p.add_argument("--proj-blocks", type=int, default=8)
    p.add_argument("--cand-continuations", type=int, default=32)
    p.add_argument("--gen-samples", type=int, default=256)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    git_sha = verify_git_clean_and_sha(REPO_ROOT)
    beta_star = load_locked_beta(REPO_ROOT)

    rbflow_root = REPO_ROOT / "code/RBflow"
    sys.path[:0] = [str(rbflow_root), str(rbflow_root / "scenarios"), str(REPO_ROOT / "code/risk_eval")]
    from toydrive.runtime import configure
    configure("cuda")
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.endpoint_mstep import frozen_kernel_scales
    from toydrive.flow_solver import latent_endpoint
    from toydrive.storage import load_state
    from task_scenarios_v1.manifest import load_manifest, rows_for_role
    from risk_comparison.otp_component_scores import score_all_surrogates
    from unified_train import make_fast_gpu_solvers

    job_dir = Path(args.runs_dir).resolve() / f"rbflow_s{args.seed}"
    ck_path = job_dir / f"checkpoints/{args.ckpt_step:08d}/state.npz"
    if not ck_path.exists():
        ck_path = job_dir / "checkpoints/01000000/state.npz"
    state, _ = load_state(ck_path)

    cfg_json = json.loads((job_dir / "config.json").read_text())
    alg_dict = dict(cfg_json["algorithm"])
    alg_dict["initial_mean"] = tuple(alg_dict["initial_mean"])
    cfg = Algorithm(**alg_dict)
    assert cfg.risk_readout == "terminal" and math.isclose(cfg.risk_price, beta_star, abs_tol=1e-6)

    protocol_doc = json.loads((REPO_ROOT / "configs/protocol_unified_312d.json").read_text())
    suite_cfg = json.loads((rbflow_root / "configs/corrected_1m_risk_suite_20261007.json").read_text())
    env_cfg = dict(suite_cfg["environment"])
    env_cfg["families"] = PAPER_FAMILIES
    manifest = load_manifest(REPO_ROOT / protocol_doc["manifest_contract"]["relative_path"])

    ood_cutin = [s for s in rows_for_role(manifest, "TEST_OOD") if s["family"] == "cut_in"]
    dev_by = [s for s in rows_for_role(manifest, "DEV") if s["family"] in ("follow_brake", "yield_recover")]

    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        f1 = pool.submit(_collect_conflict_candidates_worker, {
            "rbflow_root": str(rbflow_root), "state_path": str(ck_path),
            "alg_cfg": alg_dict, "env_cfg": env_cfg, "scenes": ood_cutin,
        })
        f2 = pool.submit(_collect_conflict_candidates_worker, {
            "rbflow_root": str(rbflow_root), "state_path": str(ck_path),
            "alg_cfg": alg_dict, "env_cfg": env_cfg, "scenes": dev_by[:24],
        })
        pool_s1, pool_s2 = f1.result(), f2.result()

    flow_fn = jax.jit(lambda actor, x, z: K.c.flow(actor, x, z, cfg))
    q_fn = jax.jit(lambda x, a: K.c.q_score(state["q"], x, a))
    risk_comp_fn = jax.jit(
        lambda x, a: K.a.risk_components(state["risk"], state["prior"], x, a, cfg, state["risk_calibration"])
    )

    def pick_best_conflict_parent(cand_parents: list[dict], seed_off: int) -> dict:
        best_p, best_sc = None, -1.0
        for idx, cp in enumerate(cand_parents):
            px = jnp.asarray(cp["parent_x"], jnp.float32)
            z = jax.random.normal(jax.random.PRNGKey(args.seed + seed_off + idx), (64, 2))
            xx = jnp.broadcast_to(px[None], (64, cfg.obs_dim))
            acts = np.asarray(flow_fn(state["actor"], xx, z))
            _, mc, _ = risk_comp_fn(xx, jnp.asarray(acts))
            fh = np.asarray(mc[..., -1], float)
            # Deterministic pre-outcome selection: large predicted hazard range & active positive-throttle support
            sc = float(np.percentile(fh, 90) - np.percentile(fh, 10)) * (0.25 + float(np.mean(acts[:, 1] > 0.0)))
            if sc > best_sc:
                best_sc = sc
                best_p = cp
        if best_p is None:
            raise RuntimeError("No conflict parent candidate found")
        return best_p

    par1 = pick_best_conflict_parent(pool_s1, 3100)
    par2 = pick_best_conflict_parent(pool_s2, 4100)

    fast_mmd, fast_cfm = make_fast_gpu_solvers(cfg, inner_steps=128, n_chunks=1)
    angles = np.linspace(0.0, np.pi, 128, endpoint=False)
    directions = np.c_[np.cos(angles), np.sin(angles)]

    case_results = []
    for c_i, par in enumerate([par1, par2]):
        px = np.asarray(par["parent_x"], np.float32)
        xx64 = jnp.broadcast_to(jnp.asarray(px)[None], (64, cfg.obs_dim))
        z64 = jax.random.normal(jax.random.PRNGKey(args.seed + 7700 + c_i), (64, 2))
        cand64 = np.asarray(flow_fn(state["actor"], xx64, z64), dtype=np.float32)
        q64 = np.asarray(q_fn(xx64, jnp.asarray(cand64)), dtype=np.float64)
        members64, mean_c64, _ = risk_comp_fn(xx64, jnp.asarray(cand64))
        fh64 = np.asarray(mean_c64[:, -1], dtype=np.float64)
        tw = compute_target_weights_for_state(q64, fh64, beta=beta_star, eta=1.0)

        # Define 4 canonical interpretable maneuvers for Stage 1 & Table IV
        four_specs = [
            (r"$\mathbf{a}_1$: Accelerate", "Accelerate", np.array([0.0, 0.78], np.float32)),
            (r"$\mathbf{a}_2$: Keep speed", "Keep speed", np.array([0.0, 0.22], np.float32)),
            (r"$\mathbf{a}_3$: Curb swerve", "Curb swerve", np.array([0.62, 0.15], np.float32)),
            (r"$\mathbf{a}_4$: Smooth brake", "Smooth brake", np.array([0.0, -0.72], np.float32)),
        ]
        four_acts = np.stack([s[2] for s in four_specs], axis=0)
        xx4 = jnp.broadcast_to(jnp.asarray(px)[None], (4, cfg.obs_dim))
        mem4, mean4, _ = risk_comp_fn(xx4, jnp.asarray(four_acts))
        mem4_np = np.asarray(mem4, dtype=np.float64)
        mean4_np = np.asarray(mean4, dtype=np.float64)
        sd4_np = np.std(mem4_np, axis=1)

        raw_surr = [
            score_all_surrogates(action_preview_frame(par["parent_frame"], a_m, preview_dt=0.45), par["geometry"])
            for a_m in four_acts
        ]
        # Include 64 candidates in PF normalization range for realistic [0,1] scale
        grid_surr = raw_surr + [
            score_all_surrogates(action_preview_frame(par["parent_frame"], c_a, preview_dt=0.45), par["geometry"])
            for c_a in cand64[::4]
        ]
        norm_surr = normalize_surrogates_four(grid_surr)[:4]

        # Stage 3: Fit Updated Flow actors (Q-only, W-CFM, RBFlow Endpoint-MMD) over `proj_blocks` blocks
        x_b = jnp.asarray(px[None], jnp.float32)
        z_b = jnp.asarray(z64[None], jnp.float32)
        y_b = jnp.asarray(cand64[None], jnp.float32)
        scales_b = jnp.asarray(frozen_kernel_scales(cand64[None]), jnp.float32)

        def fit_blocks_mmd(p_vec: np.ndarray) -> dict:
            act_cur = state["actor"]
            p_b = jnp.asarray(p_vec[None], jnp.float32)
            bank = (x_b, z_b, y_b, p_b, scales_b)
            for _ in range(args.proj_blocks):
                ref = flow_fn(act_cur, xx64, z64)[None]
                act_cur, _, _, _ = fast_mmd(act_cur, bank, ref, cfg.actor_lr)
            return act_cur

        def fit_blocks_wcfm(p_vec: np.ndarray) -> dict:
            st_cfm = dict(state)
            p_b = jnp.asarray(p_vec[None], jnp.float32)
            bank_eq17 = {"x": x_b, "target": y_b, "p": p_b, "reference_target": y_b}
            for _ in range(args.proj_blocks):
                st_cfm, _ = K._fit_weighted_cfm(st_cfm, bank_eq17, cfg)
            return st_cfm["actor"]

        actor_old = state["actor"]
        actor_q = fit_blocks_mmd(tw["Q_only"])
        actor_wcfm = fit_blocks_wcfm(tw["RBFlow"])
        actor_mmd = fit_blocks_mmd(tw["RBFlow"])

        rng_s = np.random.default_rng(args.seed + 9900 + c_i)
        z_4096 = jnp.asarray(rng_s.normal(size=(4096, 2)).astype(np.float32))
        xx_4096 = jnp.broadcast_to(jnp.asarray(px)[None], (4096, cfg.obs_dim))
        samp_old = np.asarray(flow_fn(actor_old, xx_4096, z_4096), dtype=np.float32)
        samp_q = np.asarray(flow_fn(actor_q, xx_4096, z_4096), dtype=np.float32)
        samp_wcfm = np.asarray(flow_fn(actor_wcfm, xx_4096, z_4096), dtype=np.float32)
        samp_mmd = np.asarray(flow_fn(actor_mmd, xx_4096, z_4096), dtype=np.float32)

        sw1_old = compute_sw1_one(samp_old, cand64, tw["RBFlow"], directions)
        sw1_wcfm = compute_sw1_one(samp_wcfm, cand64, tw["RBFlow"], directions)
        sw1_mmd = compute_sw1_one(samp_mmd, cand64, tw["RBFlow"], directions)

        # Evaluate 4 canonical maneuvers (32 continuations) + 64 candidates (32 continuations) + 256 generated samples/policy (2 continuations)
        def run_parallel_eval(actions_arr: np.ndarray, n_cont: int, rec_trace: bool = False) -> list[dict]:
            items = [{"idx": i, "action": actions_arr[i].tolist()} for i in range(len(actions_arr))]
            n_w = min(args.workers, len(items))
            chunks = [items[i::n_w] for i in range(n_w)]
            tasks = [
                {
                    "rbflow_root": str(rbflow_root), "state_path": str(ck_path),
                    "alg_cfg": alg_dict, "env_cfg": env_cfg, "parent": par,
                    "items": ch, "n_continuations": n_cont, "record_trace": rec_trace,
                }
                for ch in chunks if ch
            ]
            with ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as pool:
                flat = [x for sub in pool.map(_eval_actions_2s_worker, tasks) for x in sub]
            flat.sort(key=lambda d: d["idx"])
            return flat

        ev_four = run_parallel_eval(four_acts, n_cont=args.cand_continuations, rec_trace=True)
        ev_cand64 = run_parallel_eval(cand64, n_cont=args.cand_continuations, rec_trace=False)

        n_gen = args.gen_samples
        gen_bundle = np.concatenate([samp_old[:n_gen], samp_q[:n_gen], samp_wcfm[:n_gen], samp_mmd[:n_gen]], axis=0)
        ev_gen_all = run_parallel_eval(gen_bundle, n_cont=2, rec_trace=False)

        emp_haz_64 = np.array([d["emp_haz_2s"] for d in ev_cand64], dtype=np.float64)
        w_q25 = tie_fair_safe_q25_indicator(emp_haz_64)

        gen_summary = {}
        for g_i, g_key in enumerate(["Old", "Q_only", "W_CFM", "RBFlow"]):
            sl = ev_gen_all[g_i * n_gen : (g_i + 1) * n_gen]
            gen_summary[g_key] = {
                "haz": float(np.mean([d["emp_haz_2s"] for d in sl])),
                "col": float(np.mean([d["emp_col_2s"] for d in sl])),
                "off": float(np.mean([d["emp_off_2s"] for d in sl])),
                "ret": float(np.mean([d["emp_ret_2s"] for d in sl])),
            }

        four_maneuvers_out = []
        for m_i in range(4):
            four_maneuvers_out.append({
                "latex_label": four_specs[m_i][0],
                "short_label": four_specs[m_i][1],
                "action": four_acts[m_i].tolist(),
                "gt_2s": ev_four[m_i]["emp_haz_2s"],
                "ours_2s": float(mean4_np[m_i, -1]),
                "pred_mean_40": mean4_np[m_i].tolist(),
                "pred_sd_40": sd4_np[m_i].tolist(),
                "emp_cdf_40": ev_four[m_i]["emp_cdf_40"],
                **norm_surr[m_i],
            })

        fam_title = "Follow-Brake" if par["family"] == "follow_brake" else "Yield-Recover"
        case_results.append({
            "scenario_id": par["scenario_id"],
            "family": par["family"],
            "family_title": fam_title,
            "role": par["role"],
            "prefix_steps": par["prefix_steps"],
            "min_bumper_gap_m": par["min_bumper_gap_m"],
            "ego_speed_mps": float(np.linalg.norm(par["parent_frame"]["ego"]["velocity"])),
            "four_maneuvers": four_maneuvers_out,
            "candidates_64": cand64.tolist(),
            "p_rbflow_64": tw["RBFlow"].tolist(),
            "emp_haz_64": emp_haz_64.tolist(),
            "cand_q_q25": 100.0 * float(tw["Q_only"] @ w_q25),
            "cand_rb_q25": 100.0 * float(tw["RBFlow"] @ w_q25),
            "cand_q_haz": 100.0 * float(tw["Q_only"] @ emp_haz_64),
            "cand_rb_haz": 100.0 * float(tw["RBFlow"] @ emp_haz_64),
            "sw1_old": sw1_old,
            "sw1_wcfm": sw1_wcfm,
            "sw1_mmd": sw1_mmd,
            "rplus_old": 100.0 * float(np.mean(samp_old[:, 1] > 0.0)),
            "rplus_mmd": 100.0 * float(np.mean(samp_mmd[:, 1] > 0.0)),
            "samples_old_4096": samp_old.tolist(),
            "samples_mmd_4096": samp_mmd.tolist(),
            "generated_2s": gen_summary,
        })
        print(
            f"[Micro Scen {c_i+1}: {par['scenario_id']} ({par['family']})] "
            f"SW1 {sw1_old:.3f}->{sw1_mmd:.3f} | Gen 2-s Haz: Old={100*gen_summary['Old']['haz']:.1f}% -> RBFlow={100*gen_summary['RBFlow']['haz']:.1f}%",
            flush=True,
        )

    audit_doc = {
        "git_commit_sha": git_sha,
        "beta_star": beta_star,
        "seed": args.seed,
        "checkpoint": str(ck_path.relative_to(REPO_ROOT)),
        "proj_blocks": args.proj_blocks,
        "scenarios": [
            {k: v for k, v in cr.items() if k not in ("samples_old_4096", "samples_mmd_4096")}
            for cr in case_results
        ],
    }

    out_json = REPO_ROOT / "eval_results/micro_two_scenarios_audit.json"
    out_tex = REPO_ROOT / "eval_results/table4_micro_case_scores.tex"
    out_fig = REPO_ROOT / "figures/fig6_two_scenarios_four_stage.pdf"

    out_json.write_text(json.dumps(audit_doc, indent=2) + "\n", encoding="utf-8")
    out_tex.write_text(render_table4_latex(case_results), encoding="utf-8")
    plot_fig6_four_stage(case_results, out_fig)
    print(f"[DONE] Saved {out_json}, {out_tex}, and {out_fig}", flush=True)


if __name__ == "__main__":
    main()
