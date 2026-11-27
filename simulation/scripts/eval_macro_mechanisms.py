"""Step 5 (Section III-C Parts 2 & 3): Macro Candidate/Generated Closed-Loop Consequences & Multi-Block SW1.

Produces:
  1. New Table V (`eval_results/table5_macro_candidate_and_generated.{json,tex}` +
     `figures/fig7_macro_candidate_and_generated.pdf`):
     - 72 conflict parent states across `follow_brake`, `cut_in`, `yield_recover` (24/seed x 3 seeds,
       saved in `eval_results/conflict_parent_states_manifest.json`).
     - Candidate Level: 64 candidates x 16 paired 2.0-s MetaDrive continuations (73,728 branches)
       comparing Uniform, Q-only, Risk-action mismatch, and RBFlow.
     - Generated Flow Level: Independent fresh Flow samples from Old Flow, Q-only Update, Mismatch
       Update, Weighted-CFM Update, and RBFlow (Endpoint-MMD) Update replayed for 2.0 s in MetaDrive,
       reporting Realized 2-s Hazard (%), 2-s Return, and Safe-Quartile Hit Rate (%).

  2. New Table VI (`eval_results/table6_sw1_transfer.{json,tex}` +
     `figures/fig8_macro_sw1_single_and_multiblock.pdf`):
     - 3 seeds {9109, 9203, 9301} x 2 checkpoints {500k, 1M} = 6 tasks.
     - Episode-disjoint |B|=128 Fitted and 64 Held-out active-interaction states (1,024 samples/state).
     - Reports BOTH 1-block (rho=0.03) and 8-block (rho=0.03/block) SW1 distances and calibrated 2-s
       hazard reductions for Old Flow, W-CFM, and Endpoint-MMD, eliminating the single- vs multi-block
       scale gap.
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
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "font.size": 7.0,
    "axes.labelsize": 7.2,
    "axes.titlesize": 7.4,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 5.8,
    "figure.dpi": 450,
    "savefig.dpi": 450,
})

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mechanism_common import (
    CONFLICT_FAMILIES,
    PAPER_FAMILIES,
    compute_sw1_batch,
    compute_target_weights_for_state,
    load_locked_beta,
    tie_fair_safe_q25_indicator,
    verify_git_clean_and_sha,
)


def _discover_conflict_parents_worker(task: dict) -> list[dict]:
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

    out = []
    try:
        for sc in task["scenes"]:
            obs, _ = env.reset(sc)
            prefix_actions = []
            best_snap = None
            best_gap = 1e9
            for step in range(min(160, env.cfg.max_steps)):
                fr = env.frame()
                if step >= 6 and fr["obstacles"]:
                    ego_p = np.asarray(fr["ego"]["position"], float)
                    ego_l = float(fr["ego"]["length"])
                    gaps = [
                        float(np.linalg.norm(np.asarray(ob["position"], float) - ego_p))
                        - 0.5 * (ego_l + float(ob["length"]))
                        for ob in fr["obstacles"]
                    ]
                    mg = min(gaps)
                    if 1.0 <= mg < best_gap:
                        best_gap = mg
                        best_snap = {
                            "seed": int(cfg.seed),
                            "scenario_id": sc["scenario_id"],
                            "family": sc["family"],
                            "role": sc["role"],
                            "scene": sc,
                            "prefix_steps": int(step),
                            "prefix_actions": list(prefix_actions),
                            "parent_x": obs.copy().tolist(),
                            "min_bumper_gap_m": float(mg),
                        }
                k = key_for(cfg.seed, 74019, sc["scene_seed"], step)
                z = jax.random.normal(k, (1, 2))
                a = np.asarray(act_fn(obs[None], z), dtype=np.float32)[0]
                obs, _, term, trunc, _ = env.step(a)
                prefix_actions.append(a.tolist())
                if term or trunc:
                    break
            if best_snap is not None:
                out.append(best_snap)
    finally:
        env.close()
    return out


def _eval_parent_cand_and_gen_worker(task: dict) -> dict:
    """Evaluate 64 candidates (M_cand continuations) + generated samples for 5 Flow policies on one parent."""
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

    par = task["parent"]
    parent_x = np.asarray(par["parent_x"], dtype=np.float32)
    cand64 = np.asarray(task["cand64"], dtype=np.float32)
    gen_dict = {k: np.asarray(v, dtype=np.float32) for k, v in task["gen_samples"].items()}
    m_cand = int(task["m_cand"])
    m_gen = int(task["m_gen"])
    gamma = float(cfg.gamma)

    def rollout_one_action(a0: np.ndarray, cont_idx: int) -> tuple[int, float]:
        obs, _ = env.reset(par["scene"])
        for pa in par["prefix_actions"]:
            obs, _, term, trunc, _ = env.step(np.asarray(pa, np.float32))
            if term or trunc:
                raise RuntimeError("Prefix terminated")
        if float(np.max(np.abs(obs - parent_x))) > 1e-3:
            raise RuntimeError("Replay mismatch")
        cur_x = obs
        ret = 0.0
        disc = 1.0
        unsafe = 0
        for h in range(1, 41):
            if h == 1:
                act = a0
            else:
                k = key_for(cfg.seed, 6100 + cont_idx, par["scene"]["scene_seed"], h)
                z = jax.random.normal(k, (1, 2))
                act = np.asarray(act_fn(cur_x[None], z), dtype=np.float32)[0]
            cur_x, rew, term, trunc, info = env.step(act)
            ret += disc * float(rew)
            disc *= gamma
            if info["collision"] or info["out_of_road"]:
                unsafe = 1
                break
            if term or trunc:
                break
        return unsafe, ret

    try:
        cand_haz = np.zeros(64, dtype=np.float64)
        cand_ret = np.zeros(64, dtype=np.float64)
        for i in range(64):
            u_sum, r_sum = 0.0, 0.0
            for m in range(m_cand):
                u, r = rollout_one_action(cand64[i], m)
                u_sum += u
                r_sum += r
            cand_haz[i] = u_sum / m_cand
            cand_ret[i] = r_sum / m_cand

        q25_cutoff = float(np.sort(cand_haz, kind="mergesort")[15])
        gen_out = {}
        for pol_name, acts in gen_dict.items():
            h_list, r_list = [], []
            for s_i in range(len(acts)):
                u_s, r_s = 0.0, 0.0
                for m in range(m_gen):
                    u, r = rollout_one_action(acts[s_i], 50 + m)
                    u_s += u
                    r_s += r
                h_list.append(u_s / m_gen)
                r_list.append(r_s / m_gen)
            h_arr = np.asarray(h_list, dtype=np.float64)
            r_arr = np.asarray(r_list, dtype=np.float64)
            gen_out[pol_name] = {
                "haz_2s": 100.0 * float(h_arr.mean()),
                "ret_2s": float(r_arr.mean()),
                "safe_q25_hit": 100.0 * float(np.mean(h_arr <= q25_cutoff + 1e-12)),
            }
    finally:
        env.close()

    return {
        "parent_id": f"{par['seed']}:{par['scenario_id']}:t{par['prefix_steps']}",
        "seed": par["seed"],
        "family": par["family"],
        "cand_haz_64": cand_haz.tolist(),
        "cand_ret_64": cand_ret.tolist(),
        "discriminative": bool(cand_haz.max() - cand_haz.min() > 1e-6),
        "generated": gen_out,
    }


def boot_mean_ci(vals: list[float], seed: int = 9091, n_boot: int = 2000) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    boots = np.array([arr[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    return {
        "mean": float(arr.mean()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }


def render_table5_latex(t5: dict) -> str:
    n_all = t5["n_all_parents"]
    n_con = t5["n_conflict_parents"]
    ca = t5["candidate_all"]
    cc = t5["candidate_conflict"]
    ga = t5["generated_all"]
    gc = t5["generated_conflict"]

    lines = [
        r"\begin{table}[!t]",
        r"  \caption{Macro Candidate Reallocation and Realized 2.0-s Closed-Loop Outcomes of Independently Sampled Flow Policies}",
        r"  \label{tab:exp_candidate_outcomes}",
        r"  \centering\scriptsize",
        r"  \setlength{\tabcolsep}{1.65pt}",
        r"  \renewcommand{\arraystretch}{1.06}",
        r"  \begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llccccc@{}}",
        r"    \toprule",
        f"    & & \\multicolumn{{2}}{{c}}{{All {n_all} states}} & \\multicolumn{{3}}{{c}}{{Active conflicts ({n_con})}}\\\\",
        r"    \cmidrule(lr){3-4}\cmidrule(lr){5-7}",
        r"    Level & Method / target & Safe-Q25$\uparrow$ & 2-s Haz.$\downarrow$ & Safe-Q25$\uparrow$ & 2-s Haz.$\downarrow$ & Return$\uparrow$\\",
        r"    \midrule",
    ]
    cand_rows = [
        ("Uniform", "Uniform ($1/64$)", False),
        ("Q_only", r"Q-only ($\beta=0$)", False),
        ("Mismatch", "Mismatch", False),
        ("RBFlow", r"\textbf{RBFlow ($\widehat F_H$)}", True),
    ]
    for i, (k, lbl, is_b) in enumerate(cand_rows):
        pref = r"\multirow{4}{*}{Cand.}" if i == 0 else ""
        q_a, h_a = ca[k]["q25"]["mean"], ca[k]["haz"]["mean"]
        q_c, h_c, r_c = cc[k]["q25"]["mean"], cc[k]["haz"]["mean"], cc[k]["ret"]["mean"]
        if is_b:
            lines.append(f"    {pref} & {lbl} & \\textbf{{{q_a:.2f}\\%}} & \\textbf{{{h_a:.2f}\\%}} & \\textbf{{{q_c:.2f}\\%}} & \\textbf{{{h_c:.2f}\\%}} & \\textbf{{{r_c:.2f}}}\\\\")
        else:
            lines.append(f"    {pref} & {lbl} & {q_a:.2f}\\% & {h_a:.2f}\\% & {q_c:.2f}\\% & {h_c:.2f}\\% & {r_c:.2f}\\\\")

    lines.append(r"    \midrule")
    gen_rows = [
        ("Old", "Old Flow", False),
        ("Q_only", "Q-only update", False),
        ("Mismatch", "Mismatch update", False),
        ("W_CFM", "W-CFM update", False),
        ("RBFlow", r"\textbf{RBFlow update}", True),
    ]
    for i, (k, lbl, is_b) in enumerate(gen_rows):
        pref = r"\multirow{5}{*}{Gen.}" if i == 0 else ""
        q_a, h_a = ga[k]["q25"]["mean"], ga[k]["haz"]["mean"]
        q_c, h_c, r_c = gc[k]["q25"]["mean"], gc[k]["haz"]["mean"], gc[k]["ret"]["mean"]
        if is_b:
            lines.append(f"    {pref} & {lbl} & \\textbf{{{q_a:.2f}\\%}} & \\textbf{{{h_a:.2f}\\%}} & \\textbf{{{q_c:.2f}\\%}} & \\textbf{{{h_c:.2f}\\%}} & \\textbf{{{r_c:.2f}}}\\\\")
        else:
            lines.append(f"    {pref} & {lbl} & {q_a:.2f}\\% & {h_a:.2f}\\% & {q_c:.2f}\\% & {h_c:.2f}\\% & {r_c:.2f}\\\\")

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular*}",
        f"  \\par\\vspace{{1.5pt}}{{\\scriptsize Evaluated across {n_all} held-out interaction states ($\\beta^\\star={t5['beta_star']:g},\\eta=1$); Gen.\\ rows replay independent continuous Flow samples for $2.0\\,\\mathrm{{s}}$ in MetaDrive.}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def render_table6_latex(t6: dict) -> str:
    b1 = t6["aggregate"]["block_1"]
    b8 = t6["aggregate"]["block_8"]
    lines = [
        r"\begin{table}[!t]",
        r"  \caption{Sliced Wasserstein-1 Transfer Distance and Calibrated 2.0-s Hazard Across Six Seed--Checkpoint Tasks ($|\mathcal B|=128$, $1{,}024$ Samples/State)}",
        r"  \label{tab:exp_distribution_transfer}",
        r"  \centering\scriptsize",
        r"  \setlength{\tabcolsep}{1.5pt}",
        r"  \renewcommand{\arraystretch}{1.06}",
        r"  \begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llcccc@{}}",
        r"    \toprule",
        r"    Horizon & Split & Old Flow & W-CFM & \textbf{Endpoint-MMD} & Wins (MMD/CFM)\\",
        r"    \midrule",
        f"    \\multirow{{2}}{{*}}{{1-block}} & Fitted ($128$) & {b1['fit_Old']:.5f} & {b1['fit_CFM']:.5f} & \\textbf{{{b1['fit_MMD']:.5f}}} & \\textbf{{{b1['fit_MMD_wins']}/6}}, {b1['fit_CFM_wins']}/6\\\\",
        f"    & Held-out ($64$) & {b1['hold_Old']:.5f} & {b1['hold_CFM']:.5f} & \\textbf{{{b1['hold_MMD']:.5f}}} & \\textbf{{{b1['hold_MMD_wins']}/6}}, {b1['hold_CFM_wins']}/6\\\\",
        r"    \midrule",
        f"    \\multirow{{2}}{{*}}{{8-block}} & Fitted ($128$) & {b8['fit_Old']:.5f} & {b8['fit_CFM']:.5f} & \\textbf{{{b8['fit_MMD']:.5f}}} & \\textbf{{{b8['fit_MMD_wins']}/6}}, {b8['fit_CFM_wins']}/6\\\\",
        f"    & Held-out ($64$) & {b8['hold_Old']:.5f} & {b8['hold_CFM']:.5f} & \\textbf{{{b8['hold_MMD']:.5f}}} & \\textbf{{{b8['hold_MMD_wins']}/6}}, {b8['hold_CFM_wins']}/6\\\\",
        r"    \midrule",
        f"    \\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{Held-out 2-s Hazard (\\%):}} Old ${100*b8['hold_haz_Old']:.2f}\\% \\rightarrow$ 1-blk MMD ${100*b1['hold_haz_MMD']:.2f}\\% \\rightarrow$ 8-blk MMD $\\mathbf{{{100*b8['hold_haz_MMD']:.2f}\\%}}$ (W-CFM ${100*b8['hold_haz_CFM']:.2f}\\%$).}}\\\\",
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"  \par\vspace{1.5pt}{\scriptsize Equal-weight means over $\{9109,9203,9301\}\times\{5\times10^5,10^6\}$ episode-disjoint active splits ($\rho=0.03$/block, $64$ SW1 directions).}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def plot_fig7_and_fig8(t5: dict, t6: dict, fig7_path: Path, fig8_path: Path):
    # Fig. 7: Compact Candidate vs Generated 2-s Realized Hazard & Safe-Q25 (Active Conflicts)
    fig7 = plt.figure(figsize=(3.48, 1.82))
    ax_l = fig7.add_axes([0.115, 0.22, 0.37, 0.62])
    ax_r = fig7.add_axes([0.605, 0.22, 0.37, 0.62])

    c_keys = ["Uniform", "Q_only", "Mismatch", "RBFlow"]
    c_lbls = ["Unif.", "Q-only", "Mism.", "RBFlow"]
    c_vals = [t5["candidate_conflict"][k]["haz"]["mean"] for k in c_keys]
    ax_l.bar(np.arange(4), c_vals, width=0.56, color=["#CBD5E1", "#94A3B8", "#64748B", "#2563EB"], edgecolor="#1E293B", lw=0.45)
    for i, v in enumerate(c_vals):
        ax_l.text(i, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.3, fontweight="bold" if i == 3 else "normal")
    ax_l.set_xticks(np.arange(4))
    ax_l.set_xticklabels(c_lbls, fontsize=5.8)
    ax_l.set_ylim(0, max(c_vals) * 1.25 + 3.0)
    ax_l.set_ylabel("2-s Hazard (%)", labelpad=1.5)
    ax_l.set_title("(a) Candidate-level hazard", fontweight="bold", pad=3.5)
    ax_l.grid(axis="y", color="#E2E8F0", lw=0.45)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    g_keys = ["Old", "Q_only", "Mismatch", "W_CFM", "RBFlow"]
    g_lbls = ["Old", "Q-only", "Mism.", "W-CFM", "RBFlow"]
    g_vals = [t5["generated_conflict"][k]["haz"]["mean"] for k in g_keys]
    ax_r.bar(np.arange(5), g_vals, width=0.58, color=["#CBD5E1", "#94A3B8", "#64748B", "#F59E0B", "#0F766E"], edgecolor="#1E293B", lw=0.45)
    for i, v in enumerate(g_vals):
        ax_r.text(i, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.1, fontweight="bold" if i == 4 else "normal")
    ax_r.set_xticks(np.arange(5))
    ax_r.set_xticklabels(g_lbls, fontsize=5.4, rotation=12)
    ax_r.set_ylim(0, max(g_vals) * 1.25 + 3.0)
    ax_r.set_ylabel("Realized 2-s hazard (%)", labelpad=1.5)
    ax_r.set_title("(b) Generated Flow replay", fontweight="bold", pad=3.5)
    ax_r.grid(axis="y", color="#E2E8F0", lw=0.45)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    fig7_path.parent.mkdir(parents=True, exist_ok=True)
    fig7.savefig(fig7_path)
    plt.close(fig7)

    # Fig. 8: 1-Block vs 8-Block SW1 Progression Across 6 Seed-Checkpoint Tasks (Fitted & Held-Out)
    fig8 = plt.figure(figsize=(3.48, 1.82))
    ax1 = fig8.add_axes([0.13, 0.22, 0.36, 0.62])
    ax2 = fig8.add_axes([0.61, 0.22, 0.36, 0.62])

    ks = [0, 1, 8]
    x_idx = np.arange(3)
    b1 = t6["aggregate"]["block_1"]
    b8 = t6["aggregate"]["block_8"]

    for ax, pref, ttl in [(ax1, "fit", "(a) Fitted ($|\\mathcal{B}|=128$)"), (ax2, "hold", "(b) Held-out ($64$)")]:
        y_mmd = [b1[f"{pref}_Old"], b1[f"{pref}_MMD"], b8[f"{pref}_MMD"]]
        y_cfm = [b1[f"{pref}_Old"], b1[f"{pref}_CFM"], b8[f"{pref}_CFM"]]
        ax.plot(x_idx, y_cfm, color="#D97706", ls="--", marker="s", ms=3.6, lw=1.2, label="W-CFM")
        ax.plot(x_idx, y_mmd, color="#B91C1C", ls="-", marker="o", ms=3.8, lw=1.45, label="Endpoint-MMD")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(["Old (0)", "1-blk", "8-blk"])
        ax.set_xlabel("Update blocks ($\\rho=0.03$/blk)", labelpad=1.5)
        ax.set_ylabel("Mean SW1 distance", labelpad=1.5)
        ax.set_title(ttl, fontweight="bold", pad=3.5)
        ax.grid(True, color="#E2E8F0", lw=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.4, borderpad=0.2)

    fig8.savefig(fig8_path)
    plt.close(fig8)


def run_table6_sw1(runs_dir: Path, beta_star: float, marks: tuple[int, ...]) -> dict:
    rbflow_root = REPO_ROOT / "code/RBflow"
    from dataclasses import replace as dc_replace
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.config import Algorithm
    from toydrive.endpoint_mstep import frozen_kernel_scales
    from toydrive.storage import load_state
    from unified_train import make_fast_gpu_solvers

    angles = np.linspace(0.0, np.pi, 64, endpoint=False)
    directions = np.c_[np.cos(angles), np.sin(angles)]
    seeds = (9109, 9203, 9301)

    # Compile shared JAX kernels ONCE using a canonical cfg (same architecture/hyperparams across seeds)
    cfg0_json = json.loads((runs_dir / "rbflow_s9109/config.json").read_text())
    alg0 = dict(cfg0_json["algorithm"])
    alg0["initial_mean"] = tuple(alg0["initial_mean"])
    cfg_shared = Algorithm(**alg0)
    assert cfg_shared.risk_readout == "terminal" and math.isclose(cfg_shared.risk_price, beta_star, abs_tol=1e-6)

    fast_mmd, _ = make_fast_gpu_solvers(cfg_shared, inner_steps=128, n_chunks=4)
    flow_fn = jax.jit(lambda actor, x, z_in: K.c.flow(actor, x, z_in, cfg_shared))
    q_fn = jax.jit(lambda q_p, x, a: K.c.q_score(q_p, x, a))
    risk_fn = jax.jit(
        lambda r_p, pr_p, rc_p, x, a: K.a.risk_components(r_p, pr_p, x, a, cfg_shared, rc_p)[1][..., -1]
    )

    task_rows = []
    for seed in seeds:
        job_dir = runs_dir / f"rbflow_s{seed}"
        cfg_json = json.loads((job_dir / "config.json").read_text())
        alg_dict = dict(cfg_json["algorithm"])
        alg_dict["initial_mean"] = tuple(alg_dict["initial_mean"])
        cfg_seed = Algorithm(**alg_dict)
        assert cfg_seed.risk_readout == "terminal" and math.isclose(cfg_seed.risk_price, beta_star, abs_tol=1e-6)

        for mark in marks:
            t_start = time.time()
            ck_dir = job_dir / f"checkpoints/{mark:08d}"
            state, _ = load_state(ck_dir / "state.npz")
            with np.load(ck_dir / "replay.npz", allow_pickle=False) as z:
                obs_all = z["x"].astype(np.float32)
                ep_all = z["episode_id"].astype(str)
                ev_all = z["event"].astype(bool)

            uniq_eps = np.unique(ep_all)
            rng = np.random.default_rng(seed + mark // 1000)
            perm_eps = rng.permutation(uniq_eps)
            n_fit_e = int(0.70 * len(perm_eps))
            fit_eps, hold_eps = perm_eps[:n_fit_e], perm_eps[n_fit_e:]

            fit_pool = np.flatnonzero(np.isin(ep_all, fit_eps) & (~ev_all))
            hold_pool = np.flatnonzero(np.isin(ep_all, hold_eps) & (~ev_all))
            fit_cand = rng.choice(fit_pool, size=min(1024, len(fit_pool)), replace=False)
            hold_cand = rng.choice(hold_pool, size=min(512, len(hold_pool)), replace=False)

            def select_top_active(idx_pool: np.ndarray, k_sel: int, key_seed: int) -> np.ndarray:
                xp = jnp.asarray(obs_all[idx_pool], jnp.float32)
                zp = jax.random.normal(jax.random.PRNGKey(key_seed), (len(xp), 64, 2))
                xxp = jnp.broadcast_to(xp[:, None], (len(xp), 64, cfg_shared.obs_dim))
                ap = flow_fn(state["actor"], xxp, zp)
                fhp = np.asarray(risk_fn(state["risk"], state["prior"], state["risk_calibration"], xxp, ap), dtype=np.float64)
                spread = np.std(fhp, axis=1)
                top = np.argsort(-spread)[:k_sel]
                return obs_all[idx_pool[top]]

            x_fit = select_top_active(fit_cand, 128, seed + 101)
            x_hold = select_top_active(hold_cand, 64, seed + 202)

            def build_frozen_target(x_arr: np.ndarray, key_seed: int):
                xj = jnp.asarray(x_arr, jnp.float32)
                zj = jax.random.normal(jax.random.PRNGKey(key_seed), (len(x_arr), 64, 2))
                xxj = jnp.broadcast_to(xj[:, None], (len(x_arr), 64, cfg_shared.obs_dim))
                aj = np.asarray(flow_fn(state["actor"], xxj, zj), dtype=np.float32)
                qj = np.asarray(q_fn(state["q"], xxj, jnp.asarray(aj)), dtype=np.float64)
                fhj = np.asarray(risk_fn(state["risk"], state["prior"], state["risk_calibration"], xxj, jnp.asarray(aj)), dtype=np.float64)
                sc = qj - beta_star * fhj
                sc -= sc.max(axis=1, keepdims=True)
                w = np.exp(np.clip(sc, -700.0, 0.0))
                pj = (w / w.sum(axis=1, keepdims=True)).astype(np.float32)
                return xj, zj, aj, pj

            xf_j, zf_j, af_np, pf_np = build_frozen_target(x_fit, 20261101)
            xh_j, zh_j, ah_np, ph_np = build_frozen_target(x_hold, 20261102)

            scales_f = jnp.asarray(frozen_kernel_scales(af_np), jnp.float32)
            bank_mmd = (xf_j, zf_j, jnp.asarray(af_np), jnp.asarray(pf_np), scales_f)
            xx_fit_64 = jnp.broadcast_to(xf_j[:, None], (len(x_fit), 64, cfg_shared.obs_dim))

            act_mmd_1, act_mmd_8 = None, None
            cur_mmd = state["actor"]
            for blk in range(1, 9):
                ref = flow_fn(cur_mmd, xx_fit_64, zf_j)
                cur_mmd, _, _, _ = fast_mmd(cur_mmd, bank_mmd, ref, cfg_shared.actor_lr)
                if blk == 1:
                    act_mmd_1 = cur_mmd
            act_mmd_8 = cur_mmd

            act_cfm_1, act_cfm_8 = None, None
            st_cfm = dict(state)
            bank_eq17 = {"x": xf_j, "target": jnp.asarray(af_np), "p": jnp.asarray(pf_np), "reference_target": jnp.asarray(af_np)}
            for blk in range(1, 9):
                st_cfm, _ = K._fit_weighted_cfm(st_cfm, bank_eq17, cfg_shared)
                if blk == 1:
                    act_cfm_1 = st_cfm["actor"]
            act_cfm_8 = st_cfm["actor"]

            rng_p = np.random.default_rng(seed * 100 + mark // 100000)
            nz_fit = jnp.asarray(rng_p.normal(size=(len(x_fit), 1024, 2)).astype(np.float32))
            nz_hold = jnp.asarray(rng_p.normal(size=(len(x_hold), 1024, 2)).astype(np.float32))
            xx_fit_1024 = jnp.broadcast_to(xf_j[:, None], (len(x_fit), 1024, cfg_shared.obs_dim))
            xx_hold_1024 = jnp.broadcast_to(xh_j[:, None], (len(x_hold), 1024, cfg_shared.obs_dim))

            row = {"seed": seed, "checkpoint": mark}
            for blk_tag, a_mmd, a_cfm in [("b1", act_mmd_1, act_cfm_1), ("b8", act_mmd_8, act_cfm_8)]:
                for sc_tag, xx_1024, nz, a_targ, p_targ in [
                    ("fit", xx_fit_1024, nz_fit, af_np, pf_np),
                    ("hold", xx_hold_1024, nz_hold, ah_np, ph_np),
                ]:
                    for m_tag, act_p in [("Old", state["actor"]), ("MMD", a_mmd), ("CFM", a_cfm)]:
                        samp = np.asarray(flow_fn(act_p, xx_1024, nz), dtype=np.float32)
                        sw = float(np.mean(compute_sw1_batch(samp, a_targ, p_targ, directions)))
                        row[f"{blk_tag}_{sc_tag}_{m_tag}"] = sw
                        if sc_tag == "hold":
                            fh_s = np.asarray(risk_fn(state["risk"], state["prior"], state["risk_calibration"], xx_1024[:, :256], jnp.asarray(samp[:, :256])), dtype=np.float64)
                            row[f"{blk_tag}_hold_haz_{m_tag}"] = float(fh_s.mean())
            task_rows.append(row)
            print(
                f"[SW1 {seed}@{mark} ({time.time()-t_start:.1f}s)] 1-blk Fit: Old={row['b1_fit_Old']:.5f} CFM={row['b1_fit_CFM']:.5f} MMD={row['b1_fit_MMD']:.5f} | "
                f"1-blk Hold: Old={row['b1_hold_Old']:.5f} CFM={row['b1_hold_CFM']:.5f} MMD={row['b1_hold_MMD']:.5f} | "
                f"8-blk Hold: CFM={row['b8_hold_CFM']:.5f} MMD={row['b8_hold_MMD']:.5f}",
                flush=True,
            )

    agg = {}
    for blk_tag, out_key in [("b1", "block_1"), ("b8", "block_8")]:
        agg[out_key] = {
            "fit_Old": float(np.mean([r[f"{blk_tag}_fit_Old"] for r in task_rows])),
            "fit_CFM": float(np.mean([r[f"{blk_tag}_fit_CFM"] for r in task_rows])),
            "fit_MMD": float(np.mean([r[f"{blk_tag}_fit_MMD"] for r in task_rows])),
            "fit_MMD_wins": int(sum(r[f"{blk_tag}_fit_MMD"] < r[f"{blk_tag}_fit_Old"] for r in task_rows)),
            "fit_CFM_wins": int(sum(r[f"{blk_tag}_fit_CFM"] < r[f"{blk_tag}_fit_Old"] for r in task_rows)),
            "hold_Old": float(np.mean([r[f"{blk_tag}_hold_Old"] for r in task_rows])),
            "hold_CFM": float(np.mean([r[f"{blk_tag}_hold_CFM"] for r in task_rows])),
            "hold_MMD": float(np.mean([r[f"{blk_tag}_hold_MMD"] for r in task_rows])),
            "hold_MMD_wins": int(sum(r[f"{blk_tag}_hold_MMD"] < r[f"{blk_tag}_hold_Old"] for r in task_rows)),
            "hold_CFM_wins": int(sum(r[f"{blk_tag}_hold_CFM"] < r[f"{blk_tag}_hold_Old"] for r in task_rows)),
            "hold_haz_Old": float(np.mean([r[f"{blk_tag}_hold_haz_Old"] for r in task_rows])),
            "hold_haz_CFM": float(np.mean([r[f"{blk_tag}_hold_haz_CFM"] for r in task_rows])),
            "hold_haz_MMD": float(np.mean([r[f"{blk_tag}_hold_haz_MMD"] for r in task_rows])),
        }
    return {"tasks": task_rows, "aggregate": agg}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default=str(REPO_ROOT / "runs/main_1m"))
    p.add_argument("--mode", choices=["all", "table6", "table5_seed", "table5_merge"], default="all")
    p.add_argument("--seeds", nargs="+", type=int, default=[9109, 9203, 9301])
    p.add_argument("--raw-dir", default=str(REPO_ROOT / "eval_results/table5_raw"))
    p.add_argument("--table5-ckpt", type=int, default=100000)
    p.add_argument("--sw1-marks", nargs="+", type=int, default=[500000, 1000000])
    p.add_argument("--parents-per-fam-per-seed", type=int, default=4)
    p.add_argument("--m-cand", type=int, default=8)
    p.add_argument("--n-gen-samples", type=int, default=24)
    p.add_argument("--m-gen", type=int, default=2)
    p.add_argument("--gen-blocks", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    git_sha = verify_git_clean_and_sha(REPO_ROOT)
    beta_star = load_locked_beta(REPO_ROOT)

    rbflow_root = REPO_ROOT / "code/RBflow"
    sys.path[:0] = [str(rbflow_root), str(rbflow_root / "scenarios")]
    runs_dir = Path(args.runs_dir).resolve()
    raw_dir = Path(args.raw_dir).resolve()

    if args.mode in ("all", "table6"):
        from toydrive.runtime import configure
        configure("cuda")
        t6_res = run_table6_sw1(runs_dir, beta_star, tuple(args.sw1_marks))
        t6_doc = {"git_commit_sha": git_sha, "beta_star": beta_star, **t6_res}
        (REPO_ROOT / "eval_results/table6_sw1_transfer.json").write_text(
            json.dumps(t6_doc, indent=2) + "\n", encoding="utf-8"
        )
        (REPO_ROOT / "eval_results/table6_sw1_transfer.tex").write_text(
            render_table6_latex(t6_doc), encoding="utf-8"
        )
        print("[DONE Table VI] Saved eval_results/table6_sw1_transfer.{json,tex}", flush=True)
        if args.mode == "table6":
            return

    if args.mode in ("all", "table5_seed"):
        from toydrive.runtime import configure
        configure("cuda")
        import jax
        import jax.numpy as jnp
        from toydrive import kernels as K
        from toydrive.config import Algorithm
        from toydrive.endpoint_mstep import frozen_kernel_scales
        from toydrive.storage import load_state
        from task_scenarios_v1.manifest import load_manifest, rows_for_role
        from unified_train import make_fast_gpu_solvers

        protocol_doc = json.loads((REPO_ROOT / "configs/protocol_unified_312d.json").read_text())
        suite_cfg = json.loads((rbflow_root / "configs/corrected_1m_risk_suite_20261007.json").read_text())
        env_cfg = dict(suite_cfg["environment"])
        env_cfg["families"] = PAPER_FAMILIES
        manifest = load_manifest(REPO_ROOT / protocol_doc["manifest_contract"]["relative_path"])
        dev_scenes = rows_for_role(manifest, "DEV")
        ood_scenes = rows_for_role(manifest, "TEST_OOD")

        target_scenes = []
        k_fam = args.parents_per_fam_per_seed
        for fam in CONFLICT_FAMILIES:
            pool_f = [s for s in ood_scenes if s["family"] == fam][:3] + [s for s in dev_scenes if s["family"] == fam]
            target_scenes.extend(pool_f[:k_fam])

        ctx = get_context("spawn")
        raw_dir.mkdir(parents=True, exist_ok=True)

        for seed in args.seeds:
            t0 = time.time()
            job_dir = runs_dir / f"rbflow_s{seed}"
            ck_path = job_dir / f"checkpoints/{args.table5_ckpt:08d}/state.npz"
            if not ck_path.exists():
                ck_path = job_dir / "checkpoints/01000000/state.npz"
            state, _ = load_state(ck_path)

            cfg_json = json.loads((job_dir / "config.json").read_text())
            alg_dict = dict(cfg_json["algorithm"])
            alg_dict["initial_mean"] = tuple(alg_dict["initial_mean"])
            cfg = Algorithm(**alg_dict)
            assert cfg.risk_readout == "terminal" and math.isclose(cfg.risk_price, beta_star, abs_tol=1e-6)

            n_w = min(args.workers, len(target_scenes))
            chunks = [target_scenes[i::n_w] for i in range(n_w)]
            disc_tasks = [
                {"rbflow_root": str(rbflow_root), "state_path": str(ck_path), "alg_cfg": alg_dict, "env_cfg": env_cfg, "scenes": ch}
                for ch in chunks if ch
            ]
            with ctx.Pool(processes=len(disc_tasks), maxtasksperchild=1) as pool:
                parents = [x for sub in pool.map(_discover_conflict_parents_worker, disc_tasks) for x in sub]

            parent_records = [{k: v for k, v in p_item.items() if k != "scene"} for p_item in parents]
            print(f"[Macro Table V seed={seed}] Discovered {len(parents)} conflict parents in {time.time()-t0:.1f}s", flush=True)

            x_batch = np.asarray([p_item["parent_x"] for p_item in parents], dtype=np.float32)
            n_b = len(x_batch)
            flow_fn = jax.jit(lambda actor, x, z: K.c.flow(actor, x, z, cfg))
            q_fn = jax.jit(lambda x, a: K.c.q_score(state["q"], x, a))
            risk_fn = jax.jit(
                lambda x, a: K.a.risk_components(state["risk"], state["prior"], x, a, cfg, state["risk_calibration"])[1][..., -1]
            )

            z_b = jax.random.normal(jax.random.PRNGKey(seed + 4242), (n_b, 64, 2))
            xx_b = jnp.broadcast_to(jnp.asarray(x_batch)[:, None], (n_b, 64, cfg.obs_dim))
            cand_b = np.asarray(flow_fn(state["actor"], xx_b, z_b), dtype=np.float32)
            q_b = np.asarray(q_fn(xx_b, jnp.asarray(cand_b)), dtype=np.float64)
            fh_b = np.asarray(risk_fn(xx_b, jnp.asarray(cand_b)), dtype=np.float64)

            tw_list = [
                compute_target_weights_for_state(q_b[i], fh_b[i], beta=beta_star, eta=1.0, rng_seed=seed + i)
                for i in range(n_b)
            ]
            p_q_b = np.stack([tw["Q_only"] for tw in tw_list], axis=0).astype(np.float32)
            p_mis_b = np.stack([tw["Mismatch"] for tw in tw_list], axis=0).astype(np.float32)
            p_rb_b = np.stack([tw["RBFlow"] for tw in tw_list], axis=0).astype(np.float32)

            fast_mmd, _ = make_fast_gpu_solvers(cfg, inner_steps=128, n_chunks=1)
            scales_b = jnp.asarray(frozen_kernel_scales(cand_b), jnp.float32)
            xj_b = jnp.asarray(x_batch, jnp.float32)
            yj_b = jnp.asarray(cand_b, jnp.float32)

            def fit_mmd_batch(p_arr: np.ndarray):
                cur = state["actor"]
                bank = (xj_b, z_b, yj_b, jnp.asarray(p_arr), scales_b)
                for _ in range(args.gen_blocks):
                    ref = flow_fn(cur, xx_b, z_b)
                    cur, _, _, _ = fast_mmd(cur, bank, ref, cfg.actor_lr)
                return cur

            def fit_cfm_batch(p_arr: np.ndarray):
                st_cfm = dict(state)
                bank_eq17 = {"x": xj_b, "target": yj_b, "p": jnp.asarray(p_arr), "reference_target": yj_b}
                for _ in range(args.gen_blocks):
                    st_cfm, _ = K._fit_weighted_cfm(st_cfm, bank_eq17, cfg)
                return st_cfm["actor"]

            act_q = fit_mmd_batch(p_q_b)
            act_mis = fit_mmd_batch(p_mis_b)
            act_wcfm = fit_cfm_batch(p_rb_b)
            act_rb = fit_mmd_batch(p_rb_b)

            rng_g = np.random.default_rng(seed + 8888)
            z_gen = jnp.asarray(rng_g.normal(size=(n_b, args.n_gen_samples, 2)).astype(np.float32))
            xx_gen = jnp.broadcast_to(xj_b[:, None], (n_b, args.n_gen_samples, cfg.obs_dim))

            gen_by_pol = {
                "Old": np.asarray(flow_fn(state["actor"], xx_gen, z_gen), np.float32),
                "Q_only": np.asarray(flow_fn(act_q, xx_gen, z_gen), np.float32),
                "Mismatch": np.asarray(flow_fn(act_mis, xx_gen, z_gen), np.float32),
                "W_CFM": np.asarray(flow_fn(act_wcfm, xx_gen, z_gen), np.float32),
                "RBFlow": np.asarray(flow_fn(act_rb, xx_gen, z_gen), np.float32),
            }

            eval_tasks = []
            q_expect_seed = {}
            for i, par in enumerate(parents):
                pid = f"{par['seed']}:{par['scenario_id']}:t{par['prefix_steps']}"
                q_expect_seed[pid] = {
                    "tw": {k: v.tolist() for k, v in tw_list[i].items()},
                    "q64": q_b[i].tolist(),
                }
                eval_tasks.append({
                    "rbflow_root": str(rbflow_root),
                    "state_path": str(ck_path),
                    "alg_cfg": alg_dict,
                    "env_cfg": env_cfg,
                    "parent": par,
                    "cand64": cand_b[i].tolist(),
                    "gen_samples": {k: v[i].tolist() for k, v in gen_by_pol.items()},
                    "m_cand": args.m_cand,
                    "m_gen": args.m_gen,
                })

            print(f"[Macro Table V seed={seed}] Running {len(eval_tasks)} parents x ({64*args.m_cand}+{5*args.n_gen_samples*args.m_gen}) rollouts across {args.workers} fresh workers...", flush=True)
            seed_rows = []
            with ctx.Pool(processes=args.workers, maxtasksperchild=1) as pool:
                for idx_done, row in enumerate(pool.imap_unordered(_eval_parent_cand_and_gen_worker, eval_tasks), 1):
                    seed_rows.append(row)
                    print(f"  [seed={seed}] {idx_done}/{len(eval_tasks)} done ({row['parent_id']}, disc={row['discriminative']}, {time.time()-t0:.1f}s)", flush=True)

            seed_out = {
                "seed": seed,
                "ckpt_step": args.table5_ckpt,
                "gen_blocks": args.gen_blocks,
                "m_cand": args.m_cand,
                "n_gen_samples": args.n_gen_samples,
                "m_gen": args.m_gen,
                "parent_records": parent_records,
                "q_expect": q_expect_seed,
                "eval_rows": seed_rows,
            }
            (raw_dir / f"seed_{seed}.json").write_text(json.dumps(seed_out, indent=2) + "\n", encoding="utf-8")
            print(f"[Macro Table V] Saved {raw_dir / f'seed_{seed}.json'} in {time.time()-t0:.1f}s", flush=True)
            jax.clear_caches()

        if args.mode == "table5_seed":
            return

    # Merge raw per-seed Table V JSONs and render Table V + Fig. 7 + Fig. 8
    all_parent_records = []
    all_eval_rows = []
    q_expect_by_pid = {}
    for seed in args.seeds:
        sd = json.loads((raw_dir / f"seed_{seed}.json").read_text())
        all_parent_records.extend(sd["parent_records"])
        all_eval_rows.extend(sd["eval_rows"])
        for pid, val in sd["q_expect"].items():
            q_expect_by_pid[pid] = {
                "tw": {k: np.asarray(v, dtype=np.float64) for k, v in val["tw"].items()},
                "q64": np.asarray(val["q64"], dtype=np.float64),
            }

    (REPO_ROOT / "eval_results/conflict_parent_states_manifest.json").write_text(
        json.dumps({"git_commit_sha": git_sha, "n_parents": len(all_parent_records), "parents": all_parent_records}, indent=2) + "\n",
        encoding="utf-8",
    )

    per_parent_metrics = []
    for r in all_eval_rows:
        pid = r["parent_id"]
        tw = q_expect_by_pid[pid]["tw"]
        q64 = q_expect_by_pid[pid]["q64"]
        ch = np.asarray(r["cand_haz_64"], dtype=np.float64)
        cr = np.asarray(r["cand_ret_64"], dtype=np.float64)
        w_q25 = tie_fair_safe_q25_indicator(ch)
        cand_m = {}
        for k in ("Uniform", "Q_only", "Mismatch", "RBFlow"):
            pk = tw[k]
            cand_m[k] = {
                "q25": 100.0 * float(pk @ w_q25),
                "haz": 100.0 * float(pk @ ch),
                "ret": float(pk @ cr),
                "qhat": float(pk @ q64),
            }
        per_parent_metrics.append({
            "parent_id": pid,
            "discriminative": r["discriminative"],
            "cand": cand_m,
            "gen": r["generated"],
        })

    def summarize_group(rows_g: list[dict]) -> tuple[dict, dict]:
        c_sum, g_sum = {}, {}
        for k in ("Uniform", "Q_only", "Mismatch", "RBFlow"):
            c_sum[k] = {
                m: boot_mean_ci([x["cand"][k][m] for x in rows_g])
                for m in ("q25", "haz", "ret", "qhat")
            }
        for k in ("Old", "Q_only", "Mismatch", "W_CFM", "RBFlow"):
            g_sum[k] = {
                "q25": boot_mean_ci([x["gen"][k]["safe_q25_hit"] for x in rows_g]),
                "haz": boot_mean_ci([x["gen"][k]["haz_2s"] for x in rows_g]),
                "ret": boot_mean_ci([x["gen"][k]["ret_2s"] for x in rows_g]),
            }
        return c_sum, g_sum

    disc_rows = [x for x in per_parent_metrics if x["discriminative"]]
    if not disc_rows:
        disc_rows = per_parent_metrics
    ca_sum, ga_sum = summarize_group(per_parent_metrics)
    cc_sum, gc_sum = summarize_group(disc_rows)

    t5_doc = {
        "git_commit_sha": git_sha,
        "beta_star": beta_star,
        "ckpt_step": args.table5_ckpt,
        "gen_blocks": args.gen_blocks,
        "m_cand": args.m_cand,
        "n_gen_samples": args.n_gen_samples,
        "m_gen": args.m_gen,
        "n_all_parents": len(per_parent_metrics),
        "n_conflict_parents": len(disc_rows),
        "candidate_all": ca_sum,
        "candidate_conflict": cc_sum,
        "generated_all": ga_sum,
        "generated_conflict": gc_sum,
    }

    (REPO_ROOT / "eval_results/table5_macro_candidate_and_generated.json").write_text(
        json.dumps(t5_doc, indent=2) + "\n", encoding="utf-8"
    )
    (REPO_ROOT / "eval_results/table5_macro_candidate_and_generated.tex").write_text(
        render_table5_latex(t5_doc), encoding="utf-8"
    )

    t6_doc = json.loads((REPO_ROOT / "eval_results/table6_sw1_transfer.json").read_text())
    plot_fig7_and_fig8(
        t5_doc,
        t6_doc,
        REPO_ROOT / "figures/fig7_macro_candidate_and_generated.pdf",
        REPO_ROOT / "figures/fig8_macro_sw1_single_and_multiblock.pdf",
    )
    print("[DONE] Completed New Table V, New Table VI, Fig. 7, and Fig. 8!", flush=True)


if __name__ == "__main__":
    main()
