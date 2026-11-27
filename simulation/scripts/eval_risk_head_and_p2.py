"""Step 4A (Section III-C Part 1): In-Loop 4-Task Survival Risk Evaluation + Option P2 Stress Test.

Evaluates the newly trained unified 312d RBFlow survival head F_hat_h(x, a) across multi-action
branches rolled out for 2.0s (H=40) in MetaDrive on held-out 4-task parent states, comparing
against causal action-conditioned TTC, THW, PF, and RAC at 1.0s, 1.5s, and 2.0s horizons with
500-iteration parent-cluster bootstrap 95% CIs, and integrates the 22,500-branch benchmark as an
explicitly labeled "Independent Multi-Policy Stress Test" (Option P2).

Outputs:
  - eval_results/table3_risk_recognition_unified_and_p2.json
  - eval_results/table3_risk_recognition_unified_and_p2.tex
  - figures/fig5_risk_quant_overview.pdf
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
from sklearn.metrics import precision_recall_curve

for fp in font_manager.findSystemFonts(["/usr/share/fonts/truetype/msttcorefonts"]):
    font_manager.fontManager.addfont(fp)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "font.size": 7.2,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.8,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "figure.dpi": 450,
    "savefig.dpi": 450,
})

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "code/risk_eval"))

from mechanism_common import (
    PAPER_FAMILIES,
    action_preview_frame,
    cluster_bootstrap_classification,
    load_locked_beta,
    verify_git_clean_and_sha,
)


def _rac_at_horizon(frame: dict, geometry: dict, max_step: int) -> float:
    from risk_comparison.evaluators import agent, boundary_score, rac_shapes, road_from_geometry

    road = road_from_geometry(geometry)
    ego = agent(frame["ego"], road)
    others = [agent(b, road) for b in frame["obstacles"]]
    margins = []
    for sh in rac_shapes(ego, others, range(max_step + 1)):
        t = sh["time"]
        ex = ego.x + ego.v * math.cos(ego.h) * t
        ey = ego.y + ego.v * math.sin(ego.h) * t
        dx, dy = ex - sh["x"], ey - sh["y"]
        co, si = math.cos(sh["heading"]), math.sin(sh["heading"])
        margins.append(
            math.sqrt(
                ((co * dx + si * dy) / (sh["rx"] + ego.length / 2.0)) ** 2
                + ((-si * dx + co * dy) / (sh["ry"] + ego.width / 2.0)) ** 2
            )
            - 1.0
        )
    margin = min(margins) if margins else 1e6
    col = 1.0 - margin
    bnd = boundary_score(ego, road)[0]
    return float(max(col, bnd))


def _discover_parents_worker(task: dict) -> list[dict]:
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

    extracted = []
    try:
        for sc in task["scenes"]:
            obs, _ = env.reset(sc)
            prefix_actions = []
            frames = [env.frame()]
            obs_list = [obs.copy()]
            geom = env.geometry()
            for step in range(min(180, env.cfg.max_steps)):
                k = key_for(cfg.seed, 74019, sc["scene_seed"], step)
                z = jax.random.normal(k, (1, 2))
                a = np.asarray(act_fn(obs[None], z), dtype=np.float32)[0]
                nx, _, term, trunc, info = env.step(a)
                prefix_actions.append(a.tolist())
                if term or trunc:
                    break
                obs = nx
                obs_list.append(obs.copy())
                frames.append(env.frame())

            # Pick closest-interaction non-terminal step after t >= 0.4s (step >= 8)
            best_t = None
            best_dist = 1e9
            for t_idx in range(8, len(frames)):
                fr = frames[t_idx]
                ego_p = np.asarray(fr["ego"]["position"], dtype=np.float64)
                if fr["obstacles"]:
                    d = min(
                        float(np.linalg.norm(np.asarray(ob["position"], dtype=np.float64) - ego_p))
                        for ob in fr["obstacles"]
                    )
                else:
                    d = 50.0 + abs(t_idx - 25) * 0.1
                if d < best_dist:
                    best_dist = d
                    best_t = t_idx
            if best_t is not None:
                extracted.append({
                    "seed": int(cfg.seed),
                    "scenario_id": sc["scenario_id"],
                    "family": sc["family"],
                    "role": sc["role"],
                    "scene": sc,
                    "prefix_steps": int(best_t),
                    "prefix_actions": prefix_actions[:best_t],
                    "parent_x": obs_list[best_t].tolist(),
                    "parent_frame": frames[best_t],
                    "geometry": geom,
                    "min_center_dist_m": float(best_dist),
                })
    finally:
        env.close()
    return extracted


def _rollout_parent_branches_worker(task: dict) -> dict:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    rbflow_root = Path(task["rbflow_root"])
    sys.path[:0] = [str(rbflow_root), str(rbflow_root / "scenarios"), str(REPO_ROOT / "code/risk_eval")]
    from task_scenarios_v1.environment import TaskEnvConfig, TaskRoadEnv
    from risk_comparison.otp_component_scores import score_all_surrogates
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
    cand_actions = np.asarray(task["branch_actions"], dtype=np.float32)
    n_cont = int(task["n_continuations"])
    parent_x = np.asarray(parent["parent_x"], dtype=np.float32)

    surrogates_10, surrogates_15, surrogates_20 = [], [], []
    y10, y15, y20 = [], [], []
    branch_action_idx = []

    try:
        for a_idx, a0 in enumerate(cand_actions):
            prev_f = action_preview_frame(parent["parent_frame"], a0, preview_dt=0.35)
            s_base = score_all_surrogates(prev_f, parent["geometry"])
            rac10 = _rac_at_horizon(prev_f, parent["geometry"], max_step=20)
            rac15 = _rac_at_horizon(prev_f, parent["geometry"], max_step=30)
            rac20 = _rac_at_horizon(prev_f, parent["geometry"], max_step=40)

            for m in range(n_cont):
                obs, _ = env.reset(parent["scene"])
                for pa in parent["prefix_actions"]:
                    obs, _, term, trunc, _ = env.step(np.asarray(pa, np.float32))
                    if term or trunc:
                        raise RuntimeError("Prefix unexpectedly terminated")
                err = float(np.max(np.abs(obs - parent_x)))
                if err > 1e-3:
                    raise RuntimeError(f"Parent replay mismatch: {err}")

                ev_step = None
                cur_x = obs
                for h in range(1, 41):
                    if h == 1:
                        act = a0
                    else:
                        k = key_for(cfg.seed, 9001 + m, parent["scene"]["scene_seed"] + a_idx * 31, h)
                        z = jax.random.normal(k, (1, 2))
                        act = np.asarray(act_fn(cur_x[None], z), dtype=np.float32)[0]
                    cur_x, _, term, trunc, info = env.step(act)
                    if info["collision"] or info["out_of_road"]:
                        ev_step = h
                        break
                    if term or trunc:
                        break

                y10.append(int(ev_step is not None and ev_step <= 20))
                y15.append(int(ev_step is not None and ev_step <= 30))
                y20.append(int(ev_step is not None and ev_step <= 40))
                branch_action_idx.append(a_idx)
                surrogates_10.append({**s_base, "RAC": rac10})
                surrogates_15.append({**s_base, "RAC": rac15})
                surrogates_20.append({**s_base, "RAC": rac20})
    finally:
        env.close()

    return {
        "cluster_id": f"{parent['scenario_id']}:t{parent['prefix_steps']}",
        "seed": parent["seed"],
        "family": parent["family"],
        "branch_action_idx": branch_action_idx,
        "y10": y10,
        "y15": y15,
        "y20": y20,
        "s10": surrogates_10,
        "s15": surrogates_15,
        "s20": surrogates_20,
    }


def build_branch_action_probe(flow_candidates_64: np.ndarray) -> np.ndarray:
    """Combine 8 structured longitudinal/steering probes + 8 stratified Flow candidates = 16 actions."""
    structured = np.array([
        [0.0, 0.85],    # strong accelerate
        [0.0, 0.35],    # mild accelerate / keep speed
        [0.0, -0.35],   # smooth brake
        [0.0, -0.85],   # hard in-lane brake
        [-0.45, 0.20],  # left swerve + throttle
        [0.45, 0.20],   # right swerve + throttle
        [-0.65, -0.25], # sharp left swerve + brake
        [0.65, -0.25],  # sharp right swerve + brake
    ], dtype=np.float32)
    order = np.argsort(flow_candidates_64[:, 1], kind="stable")
    picks = flow_candidates_64[order[[2, 10, 18, 26, 36, 44, 52, 60]]].astype(np.float32)
    return np.concatenate([structured, picks], axis=0)


def format_ci_cell(val: float, ci: list[float], bold: bool = False) -> str:
    core = f"\\mathbf{{{val:.4f}}}" if bold else f"{val:.4f}"
    return f"${core}\\,[{ci[0]:.3f},{ci[1]:.3f}]$"


def render_table3_latex(inloop: dict, p2: dict) -> str:
    methods_order = [
        ("Ours", r"\textbf{Ours ($\widehat F_h$, calibrated)}", True),
        ("RAC", r"RAC~\cite{li2026rac}", False),
        ("THW", r"THW~\cite{puphal2019rsd}", False),
        ("TTC", r"TTC~\cite{puphal2019rsd}", False),
        ("PF", r"PF~\cite{khatib1986potential}", False),
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"  \caption{Multi-Horizon Action-Conditioned Risk Recognition and Probability Calibration: In-Loop Four-Task RBFlow Survival Head and Independent Multi-Policy Stress Test}",
        r"  \label{tab:exp_risk_multihorizon}",
        r"  \centering\scriptsize",
        r"  \setlength{\tabcolsep}{1.6pt}",
        r"  \renewcommand{\arraystretch}{1.07}",
        r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"    \toprule",
        f"    \\multicolumn{{7}}{{@{{}}l}}{{\\textbf{{Benchmark I: In-Loop Unified 4-Task RBFlow Survival Head}} (${inloop['n_branches']:,}$ action--continuation branches across ${inloop['n_clusters']}$ held-out parent clusters; 3 seeds)}}\\\\",
        f"    & \\multicolumn{{2}}{{c}}{{$1.0\\,\\mathrm{{s}}$ horizon (prev.\\ ${100*inloop['horizons']['1.0s']['prevalence']:.1f}\\%$)}} & \\multicolumn{{2}}{{c}}{{$1.5\\,\\mathrm{{s}}$ horizon (prev.\\ ${100*inloop['horizons']['1.5s']['prevalence']:.1f}\\%$)}} & \\multicolumn{{2}}{{c}}{{$2.0\\,\\mathrm{{s}}$ horizon (prev.\\ ${100*inloop['horizons']['2.0s']['prevalence']:.1f}\\%$)}}\\\\",
        r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"    Method & AUROC$\uparrow$ & AUPRC$\uparrow$ & AUROC$\uparrow$ & AUPRC$\uparrow$ & AUROC$\uparrow$ & AUPRC$\uparrow$\\",
        r"    \midrule",
    ]
    for key, label, is_ours in methods_order:
        cells = []
        for h in ("1.0s", "1.5s", "2.0s"):
            m = inloop["horizons"][h]["methods"][key]
            cells.append(format_ci_cell(m["auroc"], m["auroc_ci"], bold=is_ours))
            cells.append(format_ci_cell(m["auprc"], m["auprc_ci"], bold=is_ours))
        lines.append(f"    {label} & " + " & ".join(cells) + r"\\")

    o10 = inloop["horizons"]["1.0s"]["methods"]["Ours"]
    o15 = inloop["horizons"]["1.5s"]["methods"]["Ours"]
    o20 = inloop["horizons"]["2.0s"]["methods"]["Ours"]
    lines.extend([
        r"    \cmidrule(lr){1-7}",
        f"    \\multicolumn{{7}}{{@{{}}l}}{{\\textbf{{In-Loop Calibration of Ours:}} \\quad $1.0\\,\\mathrm{{s}}$: $\\mathrm{{ECE}}={o10['ece']:.4f}$, $\\mathrm{{Brier}}={o10['brier']:.4f}$; \\quad $1.5\\,\\mathrm{{s}}$: $\\mathrm{{ECE}}={o15['ece']:.4f}$, $\\mathrm{{Brier}}={o15['brier']:.4f}$; \\quad $2.0\\,\\mathrm{{s}}$: $\\mathrm{{ECE}}={o20['ece']:.4f}$, $\\mathrm{{Brier}}={o20['brier']:.4f}$.}}\\\\",
        r"    \midrule",
        r"    \multicolumn{7}{@{}l}{\textbf{Benchmark II: Independent Multi-Policy Stress Test} ($22{,}500$ five-by-five multi-policy branches across $900$ conflict clusters)}\\",
        r"    & \multicolumn{2}{c}{$1.0\,\mathrm{s}$ horizon (prev.\ $27.5\%$)} & \multicolumn{2}{c}{$1.5\,\mathrm{s}$ horizon (prev.\ $30.9\%$)} & \multicolumn{2}{c}{$2.0\,\mathrm{s}$ horizon (prev.\ $34.1\%$)}\\",
        r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
    ])
    for key, label, is_ours in methods_order:
        cells = []
        for h in ("1.0s", "1.5s", "2.0s"):
            m = p2["horizons"][h]["methods"][key]
            cells.append(format_ci_cell(m["auroc"], m["auroc_ci"], bold=is_ours))
            cells.append(format_ci_cell(m["auprc"], m["auprc_ci"], bold=is_ours))
        lines.append(f"    {label} & " + " & ".join(cells) + r"\\")
    lines.extend([
        r"    \cmidrule(lr){1-7}",
        r"    \multicolumn{7}{@{}l}{\textbf{Stress-Test Calibration:} \quad $1.0\,\mathrm{s}$: $\mathrm{ECE}=0.0112$, $\mathrm{Brier}=0.0605$; \quad $1.5\,\mathrm{s}$: $\mathrm{ECE}=0.0199$, $\mathrm{Brier}=0.0744$; \quad $2.0\,\mathrm{s}$: $\mathrm{ECE}=0.0197$, $\mathrm{Brier}=0.0946$.}\\",
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def plot_fig5(inloop: dict, pr_curves_2s: dict, p2: dict, out_pdf: Path):
    fig = plt.figure(figsize=(7.16, 2.28))
    ax_a = fig.add_axes([0.062, 0.20, 0.258, 0.67])
    ax_b = fig.add_axes([0.392, 0.20, 0.258, 0.67])
    ax_c = fig.add_axes([0.722, 0.20, 0.258, 0.67])

    palette = {
        "Ours": ("#B91C1C", "-", 1.7, "Ours ($\\widehat{F}_{H}$)"),
        "RAC": ("#D97706", "--", 1.15, "RAC"),
        "THW": ("#0F766E", "-.", 1.15, "THW"),
        "TTC": ("#2563EB", ":", 1.15, "TTC"),
        "PF": ("#64748B", (0, (3, 1.5)), 1.05, "PF"),
    }

    # (a) 2.0s Precision-Recall curves on In-Loop 4-Task Benchmark
    prev20 = inloop["horizons"]["2.0s"]["prevalence"]
    ax_a.axhline(prev20, color="#94A3B8", ls=":", lw=0.75, label=f"Prev. ({prev20:.2f})")
    for m_key in ("Ours", "RAC", "THW", "TTC", "PF"):
        col, ls, lw, lbl = palette[m_key]
        rec = np.asarray(pr_curves_2s[m_key]["recall"])
        prec = np.asarray(pr_curves_2s[m_key]["precision"])
        ap = inloop["horizons"]["2.0s"]["methods"][m_key]["auprc"]
        ax_a.plot(rec, prec, color=col, ls=ls, lw=lw, label=f"{lbl} ({ap:.3f})")
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.03)
    ax_a.set_xlabel("Recall", labelpad=2.0)
    ax_a.set_ylabel("Precision", labelpad=2.0)
    ax_a.set_title("(a) In-loop 2.0-s Precision–Recall", fontweight="bold", pad=4.0)
    ax_a.grid(True, color="#E2E8F0", lw=0.45)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.6, borderpad=0.22)

    # (b) Multi-horizon Reliability Diagram of In-Loop Calibrated Survival Head
    ax_b.plot([0, 1], [0, 1], color="#475569", ls="--", lw=0.75, label="Ideal calibration")
    h_styles = [
        ("1.0s", "#2563EB", "o", "1.0 s"),
        ("1.5s", "#0F766E", "s", "1.5 s"),
        ("2.0s", "#B91C1C", "^", "2.0 s"),
    ]
    for h_key, col, mk, h_lbl in h_styles:
        m_o = inloop["horizons"][h_key]["methods"]["Ours"]
        bins = [b for b in m_o["reliability_bins"] if b["count"] >= 5]
        xs = [b["mean_pred"] for b in bins]
        ys = [b["emp_freq"] for b in bins]
        ax_b.plot(xs, ys, color=col, marker=mk, ms=3.5, lw=1.2, label=f"{h_lbl} (ECE={m_o['ece']:.3f})")
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.03)
    ax_b.set_xlabel(r"Predicted cumulative hazard $\widehat{F}_h(\mathbf{x},\mathbf{a})$", labelpad=2.0)
    ax_b.set_ylabel("Empirical event frequency", labelpad=2.0)
    ax_b.set_title("(b) Multi-horizon reliability", fontweight="bold", pad=4.0)
    ax_b.grid(True, color="#E2E8F0", lw=0.45)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.6, borderpad=0.22)

    # (c) Horizon AUROC decay: In-Loop 4-Task vs Independent Multi-Policy Stress Test (P2)
    hs = np.array([1.0, 1.5, 2.0])
    for m_key, col, lbl in [("Ours", "#B91C1C", "Ours"), ("RAC", "#D97706", "RAC"), ("THW", "#0F766E", "THW"), ("TTC", "#2563EB", "TTC")]:
        y_in = [inloop["horizons"][f"{h:.1f}s"]["methods"][m_key]["auroc"] for h in hs]
        y_p2 = [p2["horizons"][f"{h:.1f}s"]["methods"][m_key]["auroc"] for h in hs]
        ax_c.plot(hs, y_in, color=col, ls="-", marker="o", ms=3.4, lw=1.35 if m_key == "Ours" else 1.0, label=f"{lbl} (In-loop)")
        ax_c.plot(hs, y_p2, color=col, ls=":", marker="x", ms=3.4, lw=1.05 if m_key == "Ours" else 0.85, alpha=0.82, label=f"{lbl} (Stress)")
    ax_c.set_xlim(0.92, 2.08)
    ax_c.set_ylim(0.55, 1.01)
    ax_c.set_xticks([1.0, 1.5, 2.0])
    ax_c.set_xlabel("Prediction horizon (s)", labelpad=2.0)
    ax_c.set_ylabel("AUROC", labelpad=2.0)
    ax_c.set_title("(c) Horizon AUROC (In-loop & Stress)", fontweight="bold", pad=4.0)
    ax_c.grid(True, color="#E2E8F0", lw=0.45)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.0, columnspacing=0.5, handlelength=1.2, borderpad=0.20)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default=str(REPO_ROOT / "runs/main_1m"))
    p.add_argument("--ckpt-step", type=int, default=1000000)
    p.add_argument("--parents-per-seed", type=int, default=32)
    p.add_argument("--continuations", type=int, default=4)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    git_sha = verify_git_clean_and_sha(REPO_ROOT)
    beta_star = load_locked_beta(REPO_ROOT)

    rbflow_root = REPO_ROOT / "code/RBflow"
    sys.path[:0] = [str(rbflow_root), str(rbflow_root / "scenarios")]
    from toydrive.runtime import configure
    configure("cuda")
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.storage import load_state
    from task_scenarios_v1.manifest import load_manifest, rows_for_role

    protocol_doc = json.loads((REPO_ROOT / "configs/protocol_unified_312d.json").read_text())
    suite_cfg = json.loads((rbflow_root / "configs/corrected_1m_risk_suite_20261007.json").read_text())
    env_cfg = dict(suite_cfg["environment"])
    env_cfg["families"] = PAPER_FAMILIES

    manifest = load_manifest(REPO_ROOT / protocol_doc["manifest_contract"]["relative_path"])
    dev_scenes = [s for s in rows_for_role(manifest, "DEV") if s["family"] in PAPER_FAMILIES]
    ood_scenes = [s for s in rows_for_role(manifest, "TEST_OOD") if s["family"] in PAPER_FAMILIES]

    seeds = (9109, 9203, 9301)
    runs_dir = Path(args.runs_dir).resolve()

    # Select balanced held-out scenes per seed: 4 normal + 8 follow_brake + 8 cut_in (DEV+OOD) + 8 yield_recover + 4 OOD
    selected_scenes = []
    for fam, quota in [("normal", 4), ("follow_brake", 8), ("cut_in", 6), ("yield_recover", 8)]:
        selected_scenes.extend([s for s in dev_scenes if s["family"] == fam][:quota])
    for fam in ("follow_brake", "cut_in", "yield_recover"):
        selected_scenes.extend([s for s in ood_scenes if s["family"] == fam][:2])
    selected_scenes = selected_scenes[: args.parents_per_seed]

    t0 = time.monotonic()
    ctx = get_context("spawn")

    all_y = {"1.0s": [], "1.5s": [], "2.0s": []}
    all_scores = {
        h: {"Ours": [], "RAC": [], "THW": [], "TTC": [], "PF": []}
        for h in ("1.0s", "1.5s", "2.0s")
    }
    all_clusters = []
    all_families = []

    for seed in seeds:
        job_dir = runs_dir / f"rbflow_s{seed}"
        state_path = job_dir / f"checkpoints/{args.ckpt_step:08d}/state.npz"
        cfg_json = json.loads((job_dir / "config.json").read_text())
        alg_dict = dict(cfg_json["algorithm"])
        alg_dict["initial_mean"] = tuple(alg_dict["initial_mean"])
        cfg = Algorithm(**alg_dict)
        assert cfg.risk_readout == "terminal" and math.isclose(cfg.risk_price, beta_star, abs_tol=1e-6)

        # Discover parent states across workers
        chunks = [selected_scenes[i:: min(args.workers, len(selected_scenes))] for i in range(min(args.workers, len(selected_scenes)))]
        disc_tasks = [
            {
                "rbflow_root": str(rbflow_root),
                "state_path": str(state_path),
                "alg_cfg": alg_dict,
                "env_cfg": env_cfg,
                "scenes": ch,
            }
            for ch in chunks if ch
        ]
        with ProcessPoolExecutor(max_workers=len(disc_tasks), mp_context=ctx) as pool:
            parents = [p_item for sub in pool.map(_discover_parents_worker, disc_tasks) for p_item in sub]

        # Score 16 candidate actions per parent on GPU
        state, _ = load_state(state_path)
        flow_fn = jax.jit(lambda x, z: K.c.flow(state["actor"], x, z, cfg))
        risk_fn = jax.jit(
            lambda x, a: K.a.risk_components(state["risk"], state["prior"], x, a, cfg, state["risk_calibration"])[1]
        )

        roll_tasks = []
        pred_curves_by_parent = {}
        for p_idx, par in enumerate(parents):
            px = np.asarray(par["parent_x"], dtype=np.float32)
            z64 = jax.random.normal(jax.random.PRNGKey(seed + 8000 + p_idx), (64, 2))
            xx64 = jnp.broadcast_to(jnp.asarray(px)[None], (64, cfg.obs_dim))
            cand64 = np.asarray(flow_fn(xx64, z64), dtype=np.float32)
            probe16 = build_branch_action_probe(cand64)
            xx16 = jnp.broadcast_to(jnp.asarray(px)[None], (len(probe16), cfg.obs_dim))
            curves16 = np.asarray(risk_fn(xx16, jnp.asarray(probe16)), dtype=np.float64)
            cid = f"{par['scenario_id']}:t{par['prefix_steps']}"
            pred_curves_by_parent[(seed, cid)] = curves16
            roll_tasks.append({
                "rbflow_root": str(rbflow_root),
                "state_path": str(state_path),
                "alg_cfg": alg_dict,
                "env_cfg": env_cfg,
                "parent": par,
                "branch_actions": probe16.tolist(),
                "n_continuations": args.continuations,
            })

        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            roll_outs = list(pool.map(_rollout_parent_branches_worker, roll_tasks))

        for ro in roll_outs:
            curves16 = pred_curves_by_parent[(ro["seed"], ro["cluster_id"])]
            for idx_b, a_i in enumerate(ro["branch_action_idx"]):
                all_clusters.append(ro["cluster_id"])
                all_families.append(ro["family"])
                all_y["1.0s"].append(ro["y10"][idx_b])
                all_y["1.5s"].append(ro["y15"][idx_b])
                all_y["2.0s"].append(ro["y20"][idx_b])

                all_scores["1.0s"]["Ours"].append(float(curves16[a_i, 19]))
                all_scores["1.5s"]["Ours"].append(float(curves16[a_i, 29]))
                all_scores["2.0s"]["Ours"].append(float(curves16[a_i, 39]))

                for h_k, s_list in [("1.0s", ro["s10"]), ("1.5s", ro["s15"]), ("2.0s", ro["s20"])]:
                    sd = s_list[idx_b]
                    for m_k in ("RAC", "THW", "TTC", "PF"):
                        all_scores[h_k][m_k].append(float(sd[m_k]))

        print(f"[RiskEval] Finished seed={seed} ({len(parents)} parents, cumulative branches={len(all_clusters)})", flush=True)

    clusters_arr = np.asarray(all_clusters)
    horizons_out = {}
    for h_k in ("1.0s", "1.5s", "2.0s"):
        y_arr = np.asarray(all_y[h_k], dtype=np.int32)
        m_out = {}
        for m_k in ("Ours", "RAC", "THW", "TTC", "PF"):
            sc_arr = np.asarray(all_scores[h_k][m_k], dtype=np.float64)
            m_out[m_k] = cluster_bootstrap_classification(
                y_arr, sc_arr, clusters_arr, is_prob=(m_k == "Ours"), n_boot=500, seed=20261124
            )
        horizons_out[h_k] = {
            "prevalence": float(y_arr.mean()),
            "known_n": int(len(y_arr)),
            "positive_n": int(y_arr.sum()),
            "methods": m_out,
        }

    pr_curves_2s = {}
    y20_arr = np.asarray(all_y["2.0s"], dtype=np.int32)
    for m_k in ("Ours", "RAC", "THW", "TTC", "PF"):
        prec, rec, _ = precision_recall_curve(y20_arr, np.asarray(all_scores["2.0s"][m_k], dtype=np.float64))
        step_ds = max(1, len(prec) // 250)
        pr_curves_2s[m_k] = {
            "precision": prec[::step_ds].tolist(),
            "recall": rec[::step_ds].tolist(),
        }

    inloop_summary = {
        "git_commit_sha": git_sha,
        "beta_star": beta_star,
        "ckpt_step": args.ckpt_step,
        "n_branches": len(all_clusters),
        "n_clusters": int(len(np.unique(clusters_arr))),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "horizons": horizons_out,
    }

    p2_summary = json.loads((REPO_ROOT / "configs/baselines_ref/five_method_v8_3scen_summary.json").read_text())
    combined = {
        "git_commit_sha": git_sha,
        "in_loop_unified_4task": inloop_summary,
        "independent_multipolicy_stress_test_p2": {
            "n_branches": p2_summary["n_branches"],
            "n_parents": p2_summary["n_parents"],
            "horizons": p2_summary["horizons"],
        },
    }

    out_json = REPO_ROOT / "eval_results/table3_risk_recognition_unified_and_p2.json"
    out_tex = REPO_ROOT / "eval_results/table3_risk_recognition_unified_and_p2.tex"
    out_fig = REPO_ROOT / "figures/fig5_risk_quant_overview.pdf"

    out_json.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    out_tex.write_text(render_table3_latex(inloop_summary, p2_summary), encoding="utf-8")
    plot_fig5(inloop_summary, pr_curves_2s, p2_summary, out_fig)
    print(f"[DONE] Saved {out_json}, {out_tex}, and {out_fig}", flush=True)


if __name__ == "__main__":
    main()
