#!/usr/bin/env python3
"""Generate crisp single-column IEEE TIE Fig. 8b: 1-block vs 8-block SW1 transfer (Endpoint-MMD vs Eq. 17 W-CFM)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/home/aaa/data2/ZCY/rbflow_unified_20261124")
PAPER_FIG = Path("/home/aaa/data2/ZCY/paper_TITS/LATEX/V41-TIE/paper/figures/fig-new")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#005A9C"
ORANGE = "#D97706"
CRIMSON = "#C0392B"


def main() -> None:
    doc = json.loads((REPO / "eval_results/table6_sw1_transfer.json").read_text())
    tasks = doc["tasks"]
    b1 = doc["aggregate"]["block_1"]
    b8 = doc["aggregate"]["block_8"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(3.50, 2.02), dpi=300,
        gridspec_kw={"wspace": 0.34},
    )
    x = np.array([0, 1, 2])
    x_lbls = ["Old (0)", "1-blk", "8-blk"]

    configs = [
        (ax1, "fit", "(a) Fitted ($|\\mathcal{B}|=128$)", "6/6", "0/6"),
        (ax2, "hold", "(b) Held-out ($64$)", "5/6", "0/6"),
    ]

    for ax, pref, title, mmd_w, cfm_w in configs:
        # Faint individual 6 seed x checkpoint trajectories
        for r in tasks:
            ym = [r[f"b1_{pref}_Old"], r[f"b1_{pref}_MMD"], r[f"b8_{pref}_MMD"]]
            yc = [r[f"b1_{pref}_Old"], r[f"b1_{pref}_CFM"], r[f"b8_{pref}_CFM"]]
            ax.plot(x, yc, color=ORANGE, ls="--", lw=0.6, alpha=0.28, zorder=2)
            ax.plot(x, ym, color=BLUE, ls="-", lw=0.6, alpha=0.28, zorder=2)

        # Bold aggregate mean trajectories
        mean_mmd = [b1[f"{pref}_Old"], b1[f"{pref}_MMD"], b8[f"{pref}_MMD"]]
        mean_cfm = [b1[f"{pref}_Old"], b1[f"{pref}_CFM"], b8[f"{pref}_CFM"]]

        ax.plot(x, mean_cfm, color=CRIMSON, ls="--", marker="s", ms=4.2, lw=1.65,
                label=f"Eq. (28) W-CFM ({cfm_w})", zorder=4)
        ax.plot(x, mean_mmd, color=BLUE, ls="-", marker="o", ms=4.5, lw=1.85,
                label=f"Endpoint-MMD ({mmd_w})", zorder=5)

        # Clean numeric end annotations with subtle white halo
        delta_pct = 100.0 * (mean_mmd[2] - mean_cfm[2]) / mean_cfm[2]
        halo = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.84)
        ax.annotate(
            f"{mean_cfm[2]:.4f}",
            xy=(2, mean_cfm[2]),
            xytext=(1.94, mean_cfm[2] + 0.011),
            ha="right", va="bottom", fontsize=6.2, color=CRIMSON, fontweight="bold",
            bbox=halo, zorder=6,
        )
        ax.annotate(
            f"{mean_mmd[2]:.4f}\n({delta_pct:.1f}%)",
            xy=(2, mean_mmd[2]),
            xytext=(1.96, mean_mmd[2] - 0.011),
            ha="right", va="top", fontsize=6.1, color=BLUE, fontweight="bold",
            bbox=halo, zorder=6,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(x_lbls)
        ax.set_xlim(-0.18, 2.22)
        ax.set_ylim(0.015, 0.165)
        ax.set_xlabel("Update blocks ($\\rho=0.03$/blk)", labelpad=2.5)
        if pref == "fit":
            ax.set_ylabel("Mean SW1 distance $\\downarrow$", labelpad=2.5)
        ax.set_title(title, fontweight="bold", pad=5)
        ax.grid(True, linestyle=":", alpha=0.5, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper left",
            frameon=True,
            facecolor="white",
            edgecolor="#CBD5E1",
            framealpha=0.94,
            borderpad=0.25,
            handlelength=1.4,
            fontsize=5.7,
        )

    fig.subplots_adjust(left=0.145, right=0.985, top=0.88, bottom=0.19)
    out_pdf = REPO / "figures/fig8b_sw1_multiblock_tie.pdf"
    out_png = REPO / "figures/fig8b_sw1_multiblock_tie.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)

    PAPER_FIG.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_pdf, PAPER_FIG / "fig8b_sw1_multiblock_tie.pdf")
    print(f"Saved {out_pdf} and copied to {PAPER_FIG / 'fig8b_sw1_multiblock_tie.pdf'}")


if __name__ == "__main__":
    main()
