"""Aggregate III-A (Table I, Table II, Fig. 3) and III-D (Table VII + 1M Ablation Curves).

Uses ONLY newly trained unified 312d Terminal-FH + Endpoint-MMD 1M checkpoints for RBFlow
and its four Step-0-initialized 1M ablations (Q_only, Mismatch, Greedy, Weighted_CFM),
paired against the locked 11-baseline reference rows on the identical 480 ID + 90 OOD scenes.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator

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
    "axes.labelsize": 7.4,
    "axes.titlesize": 7.6,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "figure.dpi": 450,
    "savefig.dpi": 450,
})

REPO_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (9109, 9203, 9301)
DYN_FAMS = ("follow_brake", "cut_in", "yield_recover")


def summarize_three_seed_done(job_dirs: list[Path]) -> dict:
    dones = [json.loads((d / "DONE.json").read_text()) for d in job_dirs]
    assert len(dones) == 3

    def _agg_split(split_key: str) -> dict:
        ssrs = [d[split_key]["ssr"] for d in dones]
        urs = [d[split_key]["ur"] for d in dones]
        tos = [d[split_key]["to"] for d in dones]
        rets = [d[split_key]["mean_return"] for d in dones]
        by_fam = {}
        fams = dones[0][split_key]["by_family"].keys()
        for f in fams:
            f_ssrs = [d[split_key]["by_family"][f]["ssr"] for d in dones]
            f_urs = [d[split_key]["by_family"][f]["ur"] for d in dones]
            by_fam[f] = {
                "ssr_mean": float(np.mean(f_ssrs)),
                "ssr_sd": float(np.std(f_ssrs, ddof=1)),
                "ur_mean": float(np.mean(f_urs)),
                "ur_sd": float(np.std(f_urs, ddof=1)),
                "col_total": sum(d[split_key]["by_family"][f]["col"] for d in dones),
                "off_total": sum(d[split_key]["by_family"][f]["off"] for d in dones),
            }
        return {
            "ssr_mean": float(np.mean(ssrs)),
            "ssr_sd": float(np.std(ssrs, ddof=1)),
            "ur_mean": float(np.mean(urs)),
            "ur_sd": float(np.std(urs, ddof=1)),
            "to_pooled": float(np.mean(tos)),
            "return_mean": float(np.mean(rets)),
            "return_sd": float(np.std(rets, ddof=1)),
            "safe_total": sum(d[split_key]["safe_count"] for d in dones),
            "unsafe_total": sum(d[split_key]["unsafe_count"] for d in dones),
            "col_total": sum(d[split_key]["collision_count"] for d in dones),
            "off_total": sum(d[split_key]["offroad_count"] for d in dones),
            "to_total": sum(d[split_key]["timeout_count"] for d in dones),
            "n_total": sum(d[split_key]["n"] for d in dones),
            "by_family": by_fam,
            "per_seed": [
                {
                    "seed": d["seed"],
                    "ssr": d[split_key]["ssr"],
                    "ur": d[split_key]["ur"],
                    "to": d[split_key]["to"],
                    "col": d[split_key]["collision_count"],
                    "off": d[split_key]["offroad_count"],
                }
                for d in dones
            ],
        }

    id_agg = _agg_split("TEST_ID")
    ood_agg = _agg_split("TEST_OOD")
    shifts = {
        f: ood_agg["by_family"][f]["ssr_mean"] - id_agg["by_family"][f]["ssr_mean"]
        for f in DYN_FAMS
    }
    return {
        "variant": dones[0]["variant"],
        "beta": dones[0]["beta"],
        "git_shas": [d["git_commit_sha"] for d in dones],
        "TEST_ID": id_agg,
        "TEST_OOD": ood_agg,
        "OOD_minus_ID_shift_pp": shifts,
    }


def build_fig3_learning_curves(rbflow_dirs: list[Path], out_pdf: Path):
    base_rows = list(csv.DictReader((REPO_ROOT / "configs/baselines_ref/learning_all_measured_DEV.csv").open()))
    baselines = [
        ("TD3_LAG", "TD3-Lag", "#0F766E", "--", 1.15, 8),
        ("safecfm", "SafeCFM", "#D97706", "-.", 1.10, 7),
        ("dasac", "DA-SAC", "#2563EB", (0, (4, 1.5)), 1.05, 6),
        ("TD3", "TD3", "#475569", ":", 1.05, 5),
        ("FCSRL_TD3_LAG", "FCSRL", "#7C3AED", (0, (3, 1, 1, 1)), 0.95, 4),
        ("sac", "SAC", "#0284C7", (0, (2, 1.2)), 0.95, 3),
        ("cfm", "CFM", "#9333EA", (0, (5, 2)), 0.95, 2),
        ("saclag", "SAC-Lag", "#65A30D", (0, (1.2, 1.2)), 0.90, 1),
    ]

    fig = plt.figure(figsize=(3.48, 1.74))
    ax_ssr = fig.add_axes([0.115, 0.20, 0.375, 0.52])
    ax_ret = fig.add_axes([0.605, 0.20, 0.375, 0.52])
    handles = []

    # Plot new unified RBFlow first in legend
    rb_curves = [list(csv.DictReader((d / "learning_curve.csv").open())) for d in rbflow_dirs]
    common_steps = sorted(set.intersection(*[{int(r["step"]) for r in c} for c in rb_curves]))
    xx_rb = np.array(common_steps, dtype=np.float64) / 1e6
    grid_rb = np.linspace(xx_rb.min(), xx_rb.max(), 200)
    for ax, col_key, is_pct in [(ax_ssr, "dev_ssr", True), (ax_ret, "dev_return", False)]:
        ys = []
        for c in rb_curves:
            by_s = {int(r["step"]): float(r[col_key]) for r in c}
            y = np.array([by_s[s] for s in common_steps], dtype=np.float64)
            ys.append(PchipInterpolator(xx_rb, y)(grid_rb) if len(xx_rb) >= 3 else np.interp(grid_rb, xx_rb, y))
        arr = np.stack(ys, axis=0)
        m = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        lo = np.clip(m - sd, 0.0, 100.0) if is_pct else (m - sd)
        hi = np.clip(m + sd, 0.0, 100.0) if is_pct else (m + sd)
        ax.plot(grid_rb, m, color="#B91C1C", ls="-", lw=1.70, zorder=10)
        ax.fill_between(grid_rb, lo, hi, color="#B91C1C", alpha=0.13, lw=0, zorder=9)
    handles.append(Line2D([0], [0], color="#B91C1C", ls="-", lw=1.70, label="RBFlow"))

    for code, label, color, ls, lw, zord in baselines:
        for ax, field, is_pct in [(ax_ssr, "safe_success", True), (ax_ret, "mean_return", False)]:
            vals, xx = [], None
            for s in SEEDS:
                sel = sorted([r for r in base_rows if r["method"] == code and int(r["seed"]) == s], key=lambda r: float(r["clock"]))
                x = np.array([float(r["clock"]) for r in sel]) / 1e6
                y = np.array([float(r[field]) for r in sel])
                if xx is None:
                    xx = x
                vals.append(y)
            grid = np.linspace(xx.min(), xx.max(), 200)
            interp = np.stack([PchipInterpolator(xx, y)(grid) for y in vals], axis=0)
            mean = interp.mean(axis=0)
            sd = interp.std(axis=0, ddof=1)
            lo = np.clip(mean - sd, 0.0, 100.0) if is_pct else (mean - sd)
            hi = np.clip(mean + sd, 0.0, 100.0) if is_pct else (mean + sd)
            ax.plot(grid, mean, color=color, ls=ls, lw=lw, zorder=zord)
            if code in ("TD3_LAG", "cfm", "safecfm"):
                ax.fill_between(grid, lo, hi, color=color, alpha=0.06, lw=0, zorder=zord - 1)
        handles.append(Line2D([0], [0], color=color, ls=ls, lw=lw, label=label))

    for ax, title, ylab, ylim in [
        (ax_ssr, "(a) Safe-completion rate", "SSR (%)", (0, 104)),
        (ax_ret, "(b) Mean episode return", "Mean return", (0, 260)),
    ]:
        ax.set_xlim(0.05, 1.02)
        ax.set_ylim(*ylim)
        ax.set_xticks([0.1, 0.4, 0.7, 1.0])
        ax.set_xlabel(r"Environment steps ($\times 10^6$)", labelpad=1.8)
        ax.set_ylabel(ylab, labelpad=1.8)
        ax.set_title(title, pad=3.5, fontweight="bold")
        ax.grid(True, color="#E2E8F0", lw=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.995), ncol=5,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.95,
        columnspacing=0.65, handlelength=1.45, handletextpad=0.35, borderpad=0.28,
    )
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"))
    plt.close(fig)


def build_ablation_curves(variant_dirs: dict[str, list[Path]], out_pdf: Path):
    styles = [
        ("rbflow", "RBFlow (Full)", "#B91C1C", "-", 1.65, 10),
        ("wcfm", "Weighted CFM", "#D97706", "-.", 1.20, 8),
        ("greedy", "Single-action greedy", "#2563EB", "--", 1.15, 7),
        ("q_only", "Q-only (β=0)", "#475569", ":", 1.15, 6),
        ("mismatch", "Risk–action mismatch", "#7C3AED", (0, (3, 1.2)), 1.10, 5),
    ]
    fig = plt.figure(figsize=(3.48, 1.76))
    ax_ssr = fig.add_axes([0.115, 0.20, 0.375, 0.54])
    ax_ur = fig.add_axes([0.605, 0.20, 0.375, 0.54])
    handles = []

    for vkey, label, color, ls, lw, zord in styles:
        if vkey not in variant_dirs:
            continue
        curves = [list(csv.DictReader((d / "learning_curve.csv").open())) for d in variant_dirs[vkey]]
        common_steps = sorted(set.intersection(*[{int(r["step"]) for r in c} for c in curves]))
        xx = np.array(common_steps, dtype=np.float64) / 1e6
        grid = np.linspace(xx.min(), xx.max(), 200)
        for ax, col_key in [(ax_ssr, "dev_ssr"), (ax_ur, "dev_ur")]:
            ys = []
            for c in curves:
                by_s = {int(r["step"]): float(r[col_key]) for r in c}
                y = np.array([by_s[s] for s in common_steps], dtype=np.float64)
                ys.append(PchipInterpolator(xx, y)(grid) if len(xx) >= 3 else np.interp(grid, xx, y))
            arr = np.stack(ys, axis=0)
            m = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1)
            ax.plot(grid, m, color=color, ls=ls, lw=lw, zorder=zord)
            ax.fill_between(grid, np.clip(m - sd, 0.0, 100.0), np.clip(m + sd, 0.0, 100.0), color=color, alpha=0.10, lw=0, zorder=zord - 1)
        handles.append(Line2D([0], [0], color=color, ls=ls, lw=lw, label=label))

    max_x = max(float(line.get_xdata().max()) for line in ax_ssr.get_lines()) if ax_ssr.get_lines() else 1.0
    for ax, title, ylab in [
        (ax_ssr, "(a) DEV safe-completion", "SSR (%)"),
        (ax_ur, "(b) DEV unsafe rate", "UR (%)"),
    ]:
        if max_x <= 0.55:
            ax.set_xlim(0.04, 0.52)
            ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
        else:
            ax.set_xlim(0.05, 1.02)
            ax.set_xticks([0.1, 0.4, 0.7, 1.0])
        ax.set_ylim(0, 104)
        ax.set_xlabel(r"Environment steps ($\times 10^6$)", labelpad=1.8)
        ax.set_ylabel(ylab, labelpad=1.8)
        ax.set_title(title, pad=3.5, fontweight="bold")
        ax.grid(True, color="#E2E8F0", lw=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.995), ncol=3,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.95,
        columnspacing=0.65, handlelength=1.45, handletextpad=0.35, borderpad=0.25,
    )
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", required=True, help="Directory containing {variant}_s{seed} folders")
    p.add_argument("--mode", choices=("main_only", "full_all"), default="main_only")
    p.add_argument("--tag", default="500k", help="Output suffix tag, e.g. 500k or 1m")
    args = p.parse_args()

    runs_dir = Path(args.runs_dir).resolve()
    tables_dir = REPO_ROOT / "eval_results/tables"
    figs_dir = REPO_ROOT / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    rb_dirs = [runs_dir / f"rbflow_s{s}" for s in SEEDS]
    rb_summary = summarize_three_seed_done(rb_dirs)
    (tables_dir / f"table1_table2_rbflow_{args.tag}.json").write_text(
        json.dumps(rb_summary, indent=2) + "\n", encoding="utf-8"
    )
    build_fig3_learning_curves(rb_dirs, figs_dir / f"fig3_learning_compact_{args.tag}.pdf")
    if args.tag == "1m":
        build_fig3_learning_curves(rb_dirs, figs_dir / "fig3_learning_compact.pdf")
    print(
        f"[III-A RBFlow {args.tag}] ID SSR={rb_summary['TEST_ID']['ssr_mean']:.2f}±{rb_summary['TEST_ID']['ssr_sd']:.2f}% | "
        f"OOD SSR={rb_summary['TEST_OOD']['ssr_mean']:.2f}±{rb_summary['TEST_OOD']['ssr_sd']:.2f}% | "
        f"Cut-in OOD={rb_summary['TEST_OOD']['by_family']['cut_in']['ssr_mean']:.1f}%"
    )

    if args.mode == "full_all":
        variants = ("rbflow", "q_only", "mismatch", "greedy", "wcfm")
        ablation_out = {}
        v_dirs_map = {}
        for v in variants:
            v_dirs = [runs_dir / f"{v}_s{s}" for s in SEEDS]
            v_dirs_map[v] = v_dirs
            ablation_out[v] = summarize_three_seed_done(v_dirs)
            s_v = ablation_out[v]
            print(
                f"[III-D {v:8s} {args.tag}] ID: {s_v['TEST_ID']['ssr_mean']:5.2f}±{s_v['TEST_ID']['ssr_sd']:4.2f}% "
                f"(UR {s_v['TEST_ID']['ur_mean']:5.2f}±{s_v['TEST_ID']['ur_sd']:4.2f}%, TO {s_v['TEST_ID']['to_pooled']:4.2f}%) | "
                f"OOD: {s_v['TEST_OOD']['ssr_mean']:5.2f}±{s_v['TEST_OOD']['ssr_sd']:4.2f}% "
                f"(UR {s_v['TEST_OOD']['ur_mean']:5.2f}±{s_v['TEST_OOD']['ur_sd']:4.2f}%, TO {s_v['TEST_OOD']['to_pooled']:4.2f}%)"
            )
        (tables_dir / f"table7_ablation_{args.tag}.json").write_text(
            json.dumps(ablation_out, indent=2) + "\n", encoding="utf-8"
        )
        build_ablation_curves(v_dirs_map, figs_dir / f"fig_ablation_{args.tag}_curves.pdf")


if __name__ == "__main__":
    main()
