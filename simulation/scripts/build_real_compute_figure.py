#!/usr/bin/env python3
"""Generate Fig. 11: Onboard Jetson Orin CPU vs. GPU & Zero-Error CUDA Graphs profiling."""
from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/home/aaa/data2/ZCY/rbflow_unified_20261124")
PAPER_REAL_FIG = Path("/home/aaa/data2/ZCY/paper_TITS/LATEX/V41-TIE/paper/figures/real_visual")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#005A9C"
ORANGE = "#E87722"
CRIMSON = "#C0392B"
EMERALD = "#008B5E"
SLATE = "#5B6C7D"


def main() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.95), dpi=300,
        gridspec_kw={"width_ratios": [1.08, 1.02], "wspace": 0.56},
    )

    # =========================================================================
    # Panel (a): End-to-End Jetson Orin Latency (Log Scale) + P95 + Speedup
    # =========================================================================
    labels = [
        "Orin ARM CPU\n(Shadow, n=178)",
        "Orin GPU Eager\n(Shadow, n=98)",
        "Orin CUDA Graphs\n(Live + rosbag2)",
        "Orin CUDA Graphs\n(Shadow, 43k fr.)",
        "Old Flow Live\n(Graphs, β=0)",
    ]
    meds = np.array([2041.9, 930.7, 142.4, 98.8, 43.2])
    p95s = np.array([3126.0, 1040.5, 183.3, 132.4, 66.8])
    colors = [CRIMSON, ORANGE, BLUE, EMERALD, SLATE]
    annots = [
        "2042 ms (0.46 Hz, 1.0×)",
        "931 ms (1.03 Hz, 2.2×)",
        "135–150 ms (6.0 Hz)",
        "98.8 ms (8.6 Hz, 20.7×)",
        "40–47 ms (9.5 Hz)",
    ]

    y = np.arange(len(labels))
    ax1.barh(y, meds, height=0.56, color=colors, alpha=0.88, edgecolor="#1F2933", linewidth=0.6, zorder=3)

    for yi, m, p95 in zip(y, meds, p95s):
        ax1.plot([m, p95], [yi, yi], color="#111111", linewidth=1.2, zorder=4)
        ax1.plot([p95, p95], [yi - 0.14, yi + 0.14], color="#111111", linewidth=1.2, zorder=4)

    # 100 ms (10 Hz) sensor / decoupled CPU IPOPT MPC reference line
    ax1.axvline(100.0, color=BLUE, linestyle="--", linewidth=1.05, alpha=0.85, zorder=2)

    ax1.set_xscale("log")
    ax1.set_xlim(22, 180000)
    ax1.set_ylim(-0.55, 5.20)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax1.set_xlabel("Per-Frame Solve Time (ms, log scale; whisker = P95)")
    ax1.set_title("(a) Jetson Orin End-to-End Latency & Speedup", fontweight="bold", pad=8)
    ax1.grid(axis="x", which="major", linestyle=":", alpha=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for yi, p95, txt in zip(y, p95s, annots):
        weight = "bold" if yi in (2, 3) else "normal"
        ax1.text(p95 * 1.18, yi, txt, va="center", ha="left", fontsize=6.5, color="#1A1A1A", fontweight=weight)

    # Place 100 ms callout cleanly in the dedicated bottom strip (y=4.80) with arrow to x=100
    ax1.annotate(
        "100 ms (10 Hz LiDAR & CPU IPOPT MPC)",
        xy=(100.0, 4.78),
        xytext=(240.0, 4.82),
        fontsize=6.4,
        color=BLUE,
        fontweight="bold",
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0F6FC", edgecolor=BLUE, linewidth=0.55, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9, shrinkA=1, shrinkB=2),
        zorder=5,
    )

    # =========================================================================
    # Panel (b): Fine-Grained cProfile Module Breakdown (Eager vs CUDA Graphs)
    # =========================================================================
    modules = [
        "16-Step MMD Opt.\n(ODE+Bwd+Kernel)",
        "Host→GPU Copy\n(as_tensor / sync)",
        "5-Head Risk Eval\n(H=40 Survival)",
        "Init. Flow Rollout /\nSW1 Telemetry",
        "Total Core Solve\n(excl. ROS2 wrap)",
    ]
    eager_ms = np.array([737.0, 118.0, 52.0, 18.0, 925.0])
    graph_ms = np.array([52.0, 0.75, 2.0, 18.0, 72.0])

    ym = np.arange(len(modules))
    h = 0.34
    ax2.barh(ym - h / 2, eager_ms, height=h, color=ORANGE, alpha=0.88, edgecolor="#1F2933", linewidth=0.55,
             label="Eager GPU (17,908 Py calls)", zorder=3)
    ax2.barh(ym + h / 2, graph_ms, height=h, color=EMERALD, alpha=0.90, edgecolor="#1F2933", linewidth=0.55,
             label="CUDA Graphs (5,035 calls, 0.0 err.)", zorder=3)

    ax2.set_xscale("log")
    ax2.set_xlim(0.5, 16000)
    ax2.set_ylim(-0.55, 5.20)
    ax2.invert_yaxis()
    ax2.set_yticks(ym)
    ax2.set_yticklabels(modules)
    ax2.set_xticks([1e0, 1e1, 1e2, 1e3, 1e4])
    ax2.set_xlabel("Module Compute Time (ms, log scale)")
    ax2.set_title("(b) cProfile Breakdown (Eager vs. CUDA Graphs)", fontweight="bold", pad=8)
    ax2.grid(axis="x", which="major", linestyle=":", alpha=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    eager_labels = ["737 ms", "118 ms", "52 ms", "18 ms", "925 ms"]
    graph_labels = [
        "52 ms (14.2×)",
        "Static buf.",
        "2 ms (26.0×)",
        "8 + 10 ms",
        "72 ms (12.8×)",
    ]
    for yi, em, gm, el, gl in zip(ym, eager_ms, graph_ms, eager_labels, graph_labels):
        ax2.text(em * 1.18, yi - h / 2, el, va="center", ha="left", fontsize=6.5, color="#7A3B00")
        ax2.text(gm * 1.22, yi + h / 2, gl, va="center", ha="left", fontsize=6.5, color="#005538", fontweight="bold")

    # Place legend cleanly in the dedicated bottom strip inside Panel (b) (y=4.5..5.2 is empty!)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 0.005),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        borderpad=0.25,
        labelspacing=0.20,
        handlelength=1.25,
        fontsize=6.4,
    )

    fig.subplots_adjust(left=0.14, right=0.985, top=0.87, bottom=0.16)

    out_pdf = REPO / "figures" / "fig11_real_compute_orin_tie.pdf"
    out_png = REPO / "figures" / "fig11_real_compute_orin_tie.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    PAPER_REAL_FIG.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_pdf, PAPER_REAL_FIG / "fig11_real_compute_orin_tie.pdf")
    print(f"Saved {out_pdf} and copied to {PAPER_REAL_FIG / 'fig11_real_compute_orin_tie.pdf'}")


if __name__ == "__main__":
    main()
