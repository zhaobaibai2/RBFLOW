#!/usr/bin/env python3
"""Master publication-grade vector figure builder for the 10-page IEEE TIE V43 manuscript.

Strict compliance with LZ academic standards + IEEE TIE publication rules:
  1. 12 figures total (splitting old Fig. 4 -> Fig. 4 single-col Hard-OOD in III-A
     and Fig. 5 double-col Two-Stage Ablation in III-B AFTER Eq. (28); zero backward refs!).
  2. Bold-italic vectors (\\boldsymbol{x}, \\boldsymbol{a}, \\boldsymbol{s}, \\boldsymbol{z}_0,
     \\boldsymbol{\\theta}, \\boldsymbol{0}, \\boldsymbol{I}) and regular italic scalar
     components (a_steer, a_lon, a_lat, x_e, y_n, p_{x,i}^*) matching LaTeX 100%.
  3. Eliminates N symbol collision: real-vehicle coordinates use x_e [m] and y_n [m].
  4. Native IEEE widths (3.44 in single-col / 7.08 in double-col -> 0.98-1.00x LaTeX scale)
     with ALL body text, ticks, and legends >= 8.0 pt printed visual size!
  5. Fixes all 3 V42 rendering bugs:
       * Fig. 5(a) (old Fig. 4b): wide spacing + 35-deg right-aligned labels (zero overlap)
       * Fig. 11 (old Fig. 10): unified xlim(0, 28.5) + clip_on=True (zero escaping dashed lines)
       * Fig. 2: elevated opaque white top feedback pill + >= 8 pt Card (ii) scatter labels
         + generous vertical separation between top and bottom tiers
  6. Physical units in square brackets [m], [m/s], [s], [deg], [ms] per LZ standard.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

# Register Times New Roman fonts
for fp in font_manager.findSystemFonts(["/usr/share/fonts/truetype/msttcorefonts"]):
    font_manager.fontManager.addfont(fp)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.70,
    "axes.edgecolor": "#334155",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "figure.dpi": 450,
    "savefig.dpi": 450,
})

REPO = Path("/home/aaa/data2/ZCY/rbflow_unified_20261124")
PAPER_BASE = Path("/home/aaa/data2/ZCY/paper2_TIE/LATEX")
V43_FIG = PAPER_BASE / "V46/figures"
V41_SIM = PAPER_BASE / "V41-TIE/sim_upgrades"
V8_DATA = PAPER_BASE / "v39-1118/v8_figures_and_metrics/metrics_data"
V8_SVG = PAPER_BASE / "V41-TIE/paper/figures/fig_risk_identification/fig6_risk_quant_overview.svg"
V24_DATA = PAPER_BASE / "v24/evidence/source_data"
REAL_KIT = Path("/home/aaa/data/real_car/1115/real_rbflow_static")
REAL_LOGS = Path("/home/aaa/data/real_car/1124_recovered/1124/field_logs")
PREV_DIR = Path("/home/aaa/.gemini/antigravity/brain/324a11d3-5feb-4624-86c7-2075c2e85807/scratch/v46_figs")
PREV_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (9109, 9203, 9301)


def _save(fig, pdf_path: Path, prev_name: str, tight: bool = False, pad: float = 0.015):
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad)
        fig.savefig(PREV_DIR / prev_name, dpi=240, bbox_inches="tight", pad_inches=pad)
    else:
        fig.savefig(pdf_path)
        fig.savefig(PREV_DIR / prev_name, dpi=240)
    plt.close(fig)
    print(f"[OK] {pdf_path.relative_to(V43_FIG)} -> {prev_name}")


def _crop_ortho_image(raw_img: Image.Image, cam_extent, sub_extent):
    x0, x1, y0, y1 = cam_extent
    sx0, sx1, sy0, sy1 = sub_extent
    sx0, sx1 = max(x0, sx0), min(x1, sx1)
    sy0, sy1 = max(y0, sy0), min(y1, sy1)
    w, h = raw_img.size
    px0 = int(round((sx0 - x0) / (x1 - x0) * w))
    px1 = int(round((sx1 - x0) / (x1 - x0) * w))
    py0 = int(round((y1 - sy1) / (y1 - y0) * h))
    py1 = int(round((y1 - sy0) / (y1 - y0) * h))
    px0, px1 = max(0, px0), min(w, max(px0 + 1, px1))
    py0, py1 = max(0, py0), min(h, max(py0 + 1, py1))
    actual_ext = (
        x0 + px0 / w * (x1 - x0),
        x0 + px1 / w * (x1 - x0),
        y1 - py1 / h * (y1 - y0),
        y1 - py0 / h * (y1 - y0),
    )
    return raw_img.crop((px0, py0, px1, py1)), actual_ext


def _smooth_traj_from_bumper(traj_xy, ego_pos, ego_heading, ego_length, ego_width):
    pts = np.asarray(traj_xy, dtype=float)[:, :2]
    delta = pts - np.asarray(ego_pos)
    c, s = math.cos(ego_heading), math.sin(ego_heading)
    along = delta[:, 0] * c + delta[:, 1] * s
    across = -delta[:, 0] * s + delta[:, 1] * c
    outside = pts[~((np.abs(along) < ego_length * 0.46) & (np.abs(across) < ego_width * 0.50))]
    front_bumper = np.asarray(ego_pos) + np.array([c, s]) * (ego_length * 0.48)
    raw = np.vstack([front_bumper, outside]) if len(outside) else np.vstack([front_bumper, pts[-1]])
    if len(raw) < 4:
        return raw
    dists = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    if dists[-1] < 0.2:
        return raw
    s_dense = np.linspace(0.0, dists[-1], 64)
    return np.column_stack([np.interp(s_dense, dists, raw[:, 0]), np.interp(s_dense, dists, raw[:, 1])])


def _load_curves(group: str, variant: str):
    curves = []
    for s in SEEDS:
        for base in (REPO / "eval_results" / group, REPO / "runs" / group):
            p = base / f"{variant}_s{s}/learning_curve.csv"
            if p.exists():
                curves.append(list(csv.DictReader(p.open())))
                break
    return curves


# =============================================================================
# FIG. 1: Action-Conditioned Risk Motivation Scene (3.45 in native, >=8.4 pt)
# =============================================================================
def build_fig1():
    pkg = json.loads((V8_DATA / "fig1_intro_real.json").read_text())
    raw_img = Image.open(V41_SIM / "v8_scenes/fig1_intro_real_ortho.png").convert("RGB")
    ego = pkg["actors_t0"][0]
    ex, ey = ego["pos"]
    cands = pkg["candidates"]

    sub_ext = (ex - 3.3, ex + 19.3, -2.55, 6.05)
    cropped, ext = _crop_ortho_image(raw_img, pkg["camera"]["extent"], sub_ext)

    aspect = (ext[3] - ext[2]) / (ext[1] - ext[0])
    fig_w = 3.45
    road_h = fig_w * 0.98 * aspect * 0.96
    total_h = road_h + 0.46
    fig = plt.figure(figsize=(fig_w, total_h))
    ax = fig.add_axes([0.01, 0.270, 0.98, road_h / total_h])
    ax.imshow(cropped, extent=ext, interpolation="lanczos", aspect="auto")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#8E99A4")
        ax.spines[sp].set_linewidth(0.75)

    risk_cmap = LinearSegmentedColormap.from_list(
        "rbflow_risk", ["#16825D", "#5BA57B", "#E2B24A", "#D66B33", "#B42937"]
    )
    norm = Normalize(0.0, 1.0)

    label_pos_map = {
        "Brake":      (ex + 5.0,  2.00),
        "Accelerate": (ex + 14.1, 2.00),
        "Steer":      (ex + 9.0, -1.35),
    }

    traj_items = []
    for c in cands:
        pts = _smooth_traj_from_bumper(c["rep_traj"]["ego_xy"], ego["pos"], ego["heading"], ego["length"], ego["width"])
        if c["label"] == "Brake":
            pts = pts[:46].copy()
            pts[:, 1] += np.linspace(0.0, 0.22, len(pts))
        valid = (pts[:, 0] <= ext[1] - 0.5) & (pts[:, 1] >= ext[2] + 0.25) & (pts[:, 1] <= ext[3] - 0.25)
        pts = pts[valid] if valid.any() else pts[:2]
        r_val = float(c["ours_2s"])
        col = risk_cmap(norm(r_val))
        traj_items.append((c, pts, r_val, col))

    for c, pts, r_val, col in sorted(traj_items, key=lambda x: -x[2]):
        z_base = 7 if c["emp_2s"] < 0.5 else 5
        n_pts = len(pts)
        if n_pts >= 6:
            split_frac = 0.42 if c["label"] == "Brake" else 0.34
            split_i = max(5, int(round(split_frac * n_pts)))

            l_solid, = ax.plot(
                pts[:split_i + 1, 0], pts[:split_i + 1, 1],
                color=col, lw=2.55, ls="-", solid_capstyle="round", zorder=z_base + 0.6,
            )
            l_solid.set_path_effects([pe.Stroke(linewidth=4.0, foreground="white", alpha=0.95), pe.Normal()])

            l_dash, = ax.plot(
                pts[split_i:, 0], pts[split_i:, 1],
                color=col, lw=2.05, ls=(0, (3.2, 2.0)), dash_capstyle="round", zorder=z_base,
            )
            l_dash.set_path_effects([pe.Stroke(linewidth=3.4, foreground="white", alpha=0.88), pe.Normal()])

            if c["emp_2s"] < 0.5:
                arr_end = FancyArrowPatch(
                    pts[-3], pts[-1], arrowstyle="-|>", mutation_scale=10.0,
                    lw=2.2, color=col, shrinkA=0, shrinkB=0, zorder=z_base + 1,
                )
                arr_end.set_path_effects([pe.Stroke(linewidth=3.6, foreground="white", alpha=0.94), pe.Normal()])
                ax.add_patch(arr_end)
            else:
                ax.scatter(
                    [pts[-1, 0]], [pts[-1, 1]], marker="X", s=46, color=col,
                    edgecolors="white", linewidths=0.85, zorder=z_base + 1,
                )

            anchor = pts[int(0.65 * n_pts)] if c["label"] == "Brake" else (pts[-1] if c["label"] != "Steer" else pts[min(n_pts - 1, int(0.75 * n_pts))])
            ax.annotate(
                f"{c['label']} ({r_val:.2f})",
                xy=anchor, xytext=label_pos_map[c["label"]],
                fontsize=8.5, fontweight="bold", color="#1C232B",
                ha="center", va="center", zorder=10,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=1.0, alpha=0.96),
                arrowprops=dict(arrowstyle="-", lw=0.85, color=col, shrinkA=2, shrinkB=3),
            )

    ax.annotate(
        "Ego", xy=(ex, ey), xytext=(ex - 0.35, -1.62),
        fontsize=8.5, fontweight="bold", color="#1E293B",
        ha="center", va="center", zorder=10,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#3A4652", lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="-", lw=0.8, color="#3A4652", shrinkA=2, shrinkB=4),
    )

    curb_txt = ax.text(
        ex + 15.6, -2.14, "Curb / Road edge",
        fontsize=8.4, fontweight="bold", color="#7C2D12",
        ha="center", va="center", zorder=11,
    )
    curb_txt.set_path_effects([pe.Stroke(linewidth=2.4, foreground="white", alpha=0.96), pe.Normal()])
    ax.annotate(
        "", xy=(ex + 11.7, -1.90), xytext=(ex + 12.5, -2.14),
        arrowprops=dict(arrowstyle="->", lw=1.0, color="#9A3412"), zorder=11,
    )

    leg_h = [
        Line2D([0], [0], color="#1E293B", lw=2.1, ls="-", label=r"First action $\boldsymbol{a}_t$"),
        Line2D([0], [0], color="#1E293B", lw=1.7, ls=(0, (3.2, 2.0)), label=r"Continuation $\pi_k$"),
    ]
    ax.legend(
        handles=leg_h, loc="upper right", bbox_to_anchor=(0.996, 0.992),
        ncol=1, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=8.4, handlelength=1.40, handletextpad=0.28,
        borderpad=0.18, labelspacing=0.15,
    )

    cax = fig.add_axes([0.08, 0.142, 0.84, 0.056])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=risk_cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=8.4, length=2.0, pad=1.8)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#5A636C")
    cb.set_label("Calibrated 2.0-s hazard probability", fontsize=8.8, labelpad=2.0)

    _save(fig, V43_FIG / "fig-new/panels/action_risk_scene.pdf", "fig01_action_risk_scene.png", tight=True, pad=0.012)


# =============================================================================
# FIG. 2: RBFlow Architecture Framework (7.05 x 3.04 in native, >=8.2 pt -> >=8.08 pt printed!)
# =============================================================================
def build_fig2():
    NAVY, NAVY_BG = "#2B5B84", "#F4F7FB"
    AMBER, AMBER_BG = "#C86D2D", "#FCF8F3"
    TEAL, TEAL_BG = "#2E7D6B", "#F3F9F6"
    SLATE, SLATE_BG = "#334155", "#F8FAFC"
    CRIMSON, SAFE_TEAL, ROYAL = "#C0392B", "#0D9488", "#1D4ED8"
    INK, MUTED = "#0F172A", "#475569"

    FIG_W, FIG_H = 7.05, 2.94
    ASP = FIG_W / FIG_H

    def rbox(ax, x, y, w, h, fc="white", ec="#94A3B8", lw=0.78, rad=0.011, z=2, ls="-"):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={rad}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        )
        ax.add_patch(p)
        return p

    def arrow(ax, x0, y0, x1, y1, col=SLATE, lw=1.10, ms=8.2, z=8, ls="-"):
        a = FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
            color=col, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z,
        )
        ax.add_patch(a)
        return a

    def draw_suv_icon(ax, cx, cy, scale=1.0):
        s = scale
        body = np.array([
            [-0.032, -0.011], [0.032, -0.011], [0.034, 0.002], [0.021, 0.008],
            [0.012, 0.021], [-0.016, 0.021], [-0.028, 0.008], [-0.034, 0.002],
        ]) * s + np.array([cx, cy])
        ax.add_patch(Polygon(body, closed=True, facecolor="#E2E8F0", edgecolor=NAVY, lw=0.95, zorder=6))
        win = np.array([
            [-0.014, 0.018], [0.010, 0.018], [0.018, 0.009], [-0.020, 0.009],
        ]) * s + np.array([cx, cy])
        ax.add_patch(Polygon(win, closed=True, facecolor="#BAE6FD", edgecolor=NAVY, lw=0.55, zorder=7))
        ax.plot([cx - 0.001 * s, cx - 0.001 * s], [cy + 0.009 * s, cy + 0.018 * s], color=NAVY, lw=0.55, zorder=8)
        ax.add_patch(Rectangle((cx - 0.005 * s, cy + 0.021 * s), 0.010 * s, 0.005 * s, facecolor=TEAL, edgecolor=INK, lw=0.5, zorder=8))
        for r_w in (0.013, 0.020):
            th = np.linspace(-0.35, 0.45, 25)
            ax.plot(cx + (0.024 + r_w * np.cos(th)) * s, cy + (0.016 + r_w * np.sin(th) * 0.7) * s,
                    color=TEAL, lw=0.65, alpha=0.75, zorder=7)
        for wx in (-0.019, 0.019):
            ax.add_patch(Ellipse((cx + wx * s, cy - 0.011 * s), 0.012 * s, 0.012 * s * ASP,
                                 facecolor="#1E293B", edgecolor="white", lw=0.55, zorder=8))
            ax.add_patch(Ellipse((cx + wx * s, cy - 0.011 * s), 0.005 * s, 0.005 * s * ASP,
                                 facecolor="#CBD5E1", edgecolor="none", zorder=9))

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ---- TOP FEEDBACK BAR ----
    y_fb = 0.948
    ax.plot([0.838, 0.838, 0.754], [0.902, y_fb, y_fb], color=TEAL, lw=1.25, zorder=5)
    ax.plot([0.246, 0.162, 0.162], [y_fb, y_fb, 0.916], color=TEAL, lw=1.25, zorder=5)
    arrow(ax, 0.162, 0.922, 0.162, 0.900, col=TEAL, lw=1.25, ms=8.0, z=7)
    ax.text(
        0.500, y_fb + 0.006, r"Block-Wise Feedback: Feasible Descent $\boldsymbol{\theta}_{k+1}\!\rightarrow\!\pi_{k+1}$",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=TEAL, lw=0.75, alpha=1.0), zorder=10,
    )

    # ---- TOP TIER: 3 Cards (y = 0.366 to 0.900) ----
    y_top0, h_top = 0.366, 0.534
    hdr_h = 0.066
    c1_x, c1_w = 0.004, 0.320
    c2_x, c2_w = 0.340, 0.320
    c3_x, c3_w = 0.676, 0.320

    cards = [
        (c1_x, c1_w, NAVY_BG, NAVY, "(i) Shared-Continuation Evaluation"),
        (c2_x, c2_w, AMBER_BG, AMBER, "(ii) KL-Regularized Soft Target"),
        (c3_x, c3_w, TEAL_BG, TEAL, "(iii) Anchored Endpoint-MMD"),
    ]
    for cx, cw, bg, col, title in cards:
        rbox(ax, cx, y_top0, cw, h_top, fc=bg, ec=col, lw=0.95, rad=0.011, z=1)
        rbox(ax, cx, y_top0 + h_top - hdr_h, cw, hdr_h, fc=col, ec=col, lw=0.6, rad=0.009, z=2)
        ax.add_patch(Rectangle((cx, y_top0 + h_top - hdr_h), cw, 0.016, facecolor=col, edgecolor="none", zorder=2))
        ax.text(cx + cw / 2, y_top0 + h_top - hdr_h / 2, title, ha="center", va="center",
                fontsize=8.8, fontweight="bold", color="white", zorder=3)

    arrow(ax, c1_x + c1_w + 0.001, 0.635, c2_x - 0.001, 0.635, col=NAVY, lw=1.3, ms=8.8, z=8)
    arrow(ax, c2_x + c2_w + 0.001, 0.635, c3_x - 0.001, 0.635, col=AMBER, lw=1.3, ms=8.8, z=8)

    # ---- CARD 1 ----
    rbox(ax, 0.010, 0.568, 0.118, 0.252, fc="white", ec=NAVY, lw=0.72, rad=0.007, z=3)
    ax.text(0.069, 0.796, "Replay Buffer", ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY, zorder=4)
    ax.text(0.069, 0.750, r"$\mathcal{D}_{\mathrm{rec}}\!\cup\!\mathcal{D}_{\mathrm{haz}}$", ha="center", va="center", fontsize=8.4, color=INK, zorder=4)
    ax.add_patch(Rectangle((0.015, 0.680), 0.056, 0.042, facecolor="#BFDBFE", edgecolor=NAVY, lw=0.5, zorder=4))
    ax.add_patch(Rectangle((0.071, 0.680), 0.052, 0.042, facecolor="#FCA5A5", edgecolor=CRIMSON, lw=0.5, zorder=4))
    ax.text(0.043, 0.701, r"$\mathcal{D}_{\mathrm{rec}}$", ha="center", va="center", fontsize=8.2, color=NAVY, zorder=5)
    ax.text(0.097, 0.701, r"$\mathcal{D}_{\mathrm{haz}}$", ha="center", va="center", fontsize=8.2, color="#991B1B", fontweight="bold", zorder=5)
    ax.text(0.069, 0.640, r"Ratio $p_{\mathrm{haz}}$", ha="center", va="center", fontsize=8.3, color=MUTED, zorder=4)
    ax.text(0.069, 0.596, r"Mask $\chi_n$", ha="center", va="center", fontsize=8.3, color=MUTED, zorder=4)

    rbox(ax, 0.010, 0.380, 0.118, 0.168, fc="#E0ECFF", ec=NAVY, lw=0.80, rad=0.007, z=3)
    ax.text(0.069, 0.520, "Frozen Policy", ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY, zorder=4)
    ax.text(0.069, 0.464, r"$\pi_k = \pi_{\boldsymbol{\theta}_k}$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK, zorder=4)
    ax.text(0.069, 0.408, r"$K_{\mathrm{c}}$ rollouts $\boldsymbol{a}'$", ha="center", va="center", fontsize=8.2, color=MUTED, zorder=4)

    arrow(ax, 0.129, 0.720, 0.145, 0.720, col=NAVY, lw=0.85, ms=6.0, z=7)
    arrow(ax, 0.129, 0.618, 0.145, 0.484, col=NAVY, lw=0.75, ms=5.8, z=7)
    arrow(ax, 0.129, 0.495, 0.145, 0.765, col=NAVY, lw=0.78, ms=6.0, ls="--", z=7)
    arrow(ax, 0.129, 0.444, 0.145, 0.444, col=NAVY, lw=0.85, ms=6.0, ls="--", z=7)

    rbox(ax, 0.146, 0.568, 0.172, 0.252, fc="white", ec=NAVY, lw=0.75, rad=0.007, z=3)
    ax.text(0.232, 0.800, "Survival Ensemble", ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY, zorder=4)
    ax.text(0.232, 0.758, r"$\widehat{F}_h(\boldsymbol{x},\boldsymbol{a})\!\rightarrow\!\widehat{R}_{\mathrm{T}}$", ha="center", va="center", fontsize=8.3, color=INK, zorder=4)

    ax_cdf = fig.add_axes([0.192, 0.638, 0.116, 0.092], zorder=5)
    hs = np.arange(0, 41)
    ax_cdf.step(hs, 0.92 / (1 + np.exp(-(hs - 12) / 3.2)), where="post", color=CRIMSON, lw=1.2)
    ax_cdf.step(hs, 0.48 / (1 + np.exp(-(hs - 21) / 4.0)), where="post", color=AMBER, lw=1.1)
    ax_cdf.step(hs, 0.08 * (1 - np.exp(-hs / 35.0)), where="post", color=SAFE_TEAL, lw=1.2)
    ax_cdf.set_xlim(0, 40)
    ax_cdf.set_ylim(0, 1.15)
    ax_cdf.set_xticks([0, 20, 40])
    ax_cdf.set_yticks([0, 1])
    ax_cdf.tick_params(labelsize=8.2, length=1.4, pad=0.8)
    ax_cdf.set_xlabel(r"Step $h$", fontsize=8.3, labelpad=0.2)
    ax_cdf.set_ylabel(r"$\widehat{F}_h$", fontsize=8.3, labelpad=0.5)
    ax_cdf.spines["top"].set_visible(False)
    ax_cdf.spines["right"].set_visible(False)
    ax_cdf.grid(True, ls=":", lw=0.35, alpha=0.6)
    ax_cdf.text(39, 0.94, r"$\boldsymbol{a}_1$", fontsize=8.2, color=CRIMSON, ha="right", va="bottom", fontweight="bold")
    ax_cdf.text(39, 0.50, r"$\boldsymbol{a}_2$", fontsize=8.2, color=AMBER, ha="right", va="bottom", fontweight="bold")
    ax_cdf.text(39, 0.11, r"$\boldsymbol{a}_N$", fontsize=8.2, color=SAFE_TEAL, ha="right", va="bottom", fontweight="bold")

    rbox(ax, 0.146, 0.380, 0.172, 0.168, fc="white", ec=NAVY, lw=0.75, rad=0.007, z=3)
    ax.text(0.232, 0.520, "Twin Critics", ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY, zorder=4)
    ax.text(0.232, 0.464, r"$\widehat{Q}(\boldsymbol{x},\boldsymbol{a})\!=\!\min_j Q_{\boldsymbol{\psi}_j}$", ha="center", va="center", fontsize=8.3, color=INK, zorder=4)
    ax.text(0.232, 0.406, r"Target $y_{Q,n}$ under $\pi_k$", ha="center", va="center", fontsize=8.2, color=MUTED, zorder=4)

    # ---- CARD 2 ----
    rbox(ax, 0.348, 0.722, 0.304, 0.098, fc="white", ec=AMBER, lw=0.72, rad=0.007, z=3)
    ax.text(0.500, 0.794, r"Frozen $\{\boldsymbol{z}_{0,i}\}_{i=1}^N\!\sim\!\mathcal{N}(\boldsymbol{0},\boldsymbol{I})$",
            ha="center", va="center", fontsize=8.3, color=MUTED, zorder=4)
    ax.text(0.500, 0.748, r"$\boldsymbol{a}_i\!=\!G_{\boldsymbol{\theta}_k}(\boldsymbol{x},\boldsymbol{z}_{0,i}),\;\widehat{f}_i\!=\!\widehat{Q}\!-\!\beta\widehat{R}_{\mathrm{T}}$",
            ha="center", va="center", fontsize=8.3, color=INK, fontweight="bold", zorder=4)

    arrow(ax, 0.500, 0.720, 0.500, 0.692, col=AMBER, lw=0.95, ms=7.0, z=7)

    rbox(ax, 0.348, 0.380, 0.304, 0.310, fc="white", ec=AMBER, lw=0.72, rad=0.007, z=3)
    ax.text(0.500, 0.665, r"KL Target: $p_{\boldsymbol{x},i}^\star \propto \exp(\widehat{f}_i/\eta)$",
            ha="center", va="center", fontsize=8.4, color=AMBER, fontweight="bold", zorder=4)

    rng = np.random.default_rng(42)
    pts_hi = np.column_stack([rng.normal(0.15, 0.24, 18), rng.normal(0.45, 0.26, 18)])
    pts_s1 = np.column_stack([rng.normal(-0.48, 0.14, 7), rng.normal(-0.55, 0.14, 7)])
    pts_s2 = np.column_stack([rng.normal(0.32, 0.14, 6), rng.normal(-0.58, 0.13, 6)])
    pts_all = np.clip(np.vstack([pts_hi, pts_s1, pts_s2]), -0.92, 0.92)
    is_hi = np.r_[np.ones(len(pts_hi), dtype=bool), np.zeros(len(pts_s1) + len(pts_s2), dtype=bool)]
    w_star = np.r_[np.full(len(pts_hi), 0.005), rng.uniform(0.045, 0.12, len(pts_s1)), rng.uniform(0.055, 0.14, len(pts_s2))]
    w_star /= w_star.sum()

    ax_u = fig.add_axes([0.400, 0.488, 0.086, 0.108], zorder=5)
    ax_p = fig.add_axes([0.546, 0.488, 0.086, 0.108], zorder=5)

    for a_sc, ttl, weighted in [(ax_u, r"Uniform $\mu_{\boldsymbol{x},N}$", False), (ax_p, r"Target $P_{\boldsymbol{x},N}^\star$", True)]:
        a_sc.axhline(0, color="#CBD5E1", lw=0.45, ls="--", zorder=1)
        a_sc.axvline(0, color="#CBD5E1", lw=0.45, ls=":", zorder=1)
        if not weighted:
            a_sc.scatter(pts_all[~is_hi, 0], pts_all[~is_hi, 1], s=10, color=SAFE_TEAL, alpha=0.82, edgecolors="white", lw=0.25, zorder=3)
            a_sc.scatter(pts_all[is_hi, 0], pts_all[is_hi, 1], s=10, color=CRIMSON, marker="x", lw=0.75, alpha=0.82, zorder=3)
        else:
            a_sc.scatter(pts_all[is_hi, 0], pts_all[is_hi, 1], s=8, color=CRIMSON, marker="x", lw=0.65, alpha=0.48, zorder=2)
            a_sc.scatter(pts_all[~is_hi, 0], pts_all[~is_hi, 1], s=210 * w_star[~is_hi], color=SAFE_TEAL, alpha=0.88, edgecolors=NAVY, lw=0.4, zorder=4)
        a_sc.set_xlim(-1.05, 1.05)
        a_sc.set_ylim(-1.05, 1.05)
        a_sc.set_xticks([-1, 1])
        a_sc.set_yticks([-1, 1])
        a_sc.tick_params(labelsize=8.2, length=1.5, pad=0.9)
        a_sc.set_title(ttl, fontsize=8.3, fontweight="bold", pad=2.0, color=INK)
        a_sc.set_xlabel(r"$a_{\mathrm{steer}}$", fontsize=8.4, labelpad=-0.5)
        a_sc.spines["top"].set_visible(False)
        a_sc.spines["right"].set_visible(False)
    ax_u.set_ylabel(r"$a_{\mathrm{lon}}$", fontsize=8.4, labelpad=2.0)
    arrow(ax, 0.493, 0.542, 0.532, 0.542, col=AMBER, lw=1.05, ms=7.2, z=8)
    ax.text(0.512, 0.580, "KL", ha="center", va="center", fontsize=8.3, color=AMBER, fontweight="bold", zorder=8)
    ax.text(0.500, 0.398, r"Teal: safe modes  |  Red $\times$: hazard",
            ha="center", va="center", fontsize=8.2, color=MUTED, zorder=5)

    # ---- CARD 3 ----
    rbox(ax, 0.684, 0.728, 0.304, 0.092, fc="white", ec=TEAL, lw=0.72, rad=0.007, z=3)
    ax.text(0.836, 0.798, r"Same $\{\boldsymbol{z}_{0,i}\}$: $\widetilde{\boldsymbol{a}}_i(\boldsymbol{\theta})\!=\!G_{\boldsymbol{\theta}}(\boldsymbol{x},\boldsymbol{z}_{0,i})$",
            ha="center", va="center", fontsize=8.2, color=MUTED, zorder=4)
    ax.text(0.836, 0.755, r"$\mathrm{min}_{\boldsymbol{\theta}}\,\mathrm{MMD}_\kappa^2(\nu_{\boldsymbol{x},N},P_{\boldsymbol{x},N}^\star)\!+\!\lambda_{\mathrm{anc}}D_{\boldsymbol{x}}^2$",
            ha="center", va="center", fontsize=8.2, color=TEAL, fontweight="bold", zorder=4)

    rbox(ax, 0.684, 0.532, 0.304, 0.188, fc="white", ec=TEAL, lw=0.72, rad=0.007, z=3)
    ax_d = fig.add_axes([0.702, 0.576, 0.270, 0.104], zorder=5)
    xg = np.linspace(-1.1, 1.1, 180)
    old_pdf = 0.75 * np.exp(-0.5 * ((xg - 0.32) / 0.28) ** 2) + 0.22 * np.exp(-0.5 * ((xg + 0.52) / 0.22) ** 2)
    new_pdf = 0.72 * np.exp(-0.5 * ((xg + 0.52) / 0.20) ** 2) + 0.56 * np.exp(-0.5 * ((xg + 0.05) / 0.17) ** 2) + 0.06 * np.exp(-0.5 * ((xg - 0.45) / 0.22) ** 2)
    ax_d.fill_between(xg, 0, old_pdf, color="#CBD5E1", alpha=0.45, zorder=2)
    ax_d.plot(xg, old_pdf, color=MUTED, ls="--", lw=1.05, label=r"Old $\pi_k$", zorder=3)
    ax_d.fill_between(xg, 0, new_pdf, color="#99F6E4", alpha=0.58, zorder=3)
    ax_d.plot(xg, new_pdf, color=TEAL, ls="-", lw=1.3, label=r"New $\pi_{k+1}$", zorder=4)
    ax_d.annotate("", xy=(-0.44, 0.66), xytext=(0.18, 0.66),
                  arrowprops=dict(arrowstyle="-|>", color=ROYAL, lw=1.05, mutation_scale=7.5), zorder=5)
    ax_d.text(-0.13, 0.72, "MMD shift", ha="center", va="bottom", fontsize=8.2, color=ROYAL, fontweight="bold")
    ax_d.set_xlim(-1.05, 1.05)
    ax_d.set_ylim(0, 1.04)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.set_xlabel("Continuous multimodal manifold", fontsize=8.2, labelpad=1.0)
    ax_d.set_title("Endpoint Distribution Matching", fontsize=8.4, fontweight="bold", pad=2.0, color=INK)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="upper right", frameon=False, fontsize=8.2, handlelength=1.0, borderpad=0.02, labelspacing=0.08)

    rbox(ax, 0.684, 0.380, 0.304, 0.142, fc="white", ec=TEAL, lw=0.72, rad=0.007, z=3)
    ax.text(0.836, 0.504, "Same-Noise Trust Region", ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK, zorder=4)
    ax.text(0.836, 0.464, r"$\mathrm{max}_{\boldsymbol{x}}\,D_{\boldsymbol{x}}(\boldsymbol{\theta},\boldsymbol{\theta}_k)\!\leq\!\rho,\; W_2\!\leq\!\sqrt{d_{\mathrm{a}}}\rho$",
            ha="center", va="center", fontsize=8.2, color=TEAL, zorder=4)
    old_pts = [(0.742, 0.426), (0.824, 0.429), (0.906, 0.425)]
    new_pts = [(0.758, 0.433), (0.840, 0.422), (0.921, 0.432)]
    for (ox, oy), (nx, ny) in zip(old_pts, new_pts):
        ax.add_patch(Ellipse((ox, oy), 0.032, 0.032 * ASP * 0.32, facecolor="#F0FDFA", edgecolor=TEAL, ls=":", lw=0.65, zorder=4))
        ax.scatter([ox], [oy], s=11, facecolors="white", edgecolors=MUTED, lw=0.75, zorder=5)
        ax.scatter([nx], [ny], s=13, color=TEAL, edgecolors="white", lw=0.35, zorder=6)
        arrow(ax, ox, oy, nx, ny, col=ROYAL, lw=0.85, ms=5.0, z=6)
    ax.text(0.702, 0.394, r"$\circ\;\boldsymbol{a}_i$ (old)", fontsize=8.2, color=MUTED, ha="left", va="center", zorder=5)
    ax.text(0.972, 0.394, r"$\bullet\;\widetilde{\boldsymbol{a}}_i(\boldsymbol{\theta})$ (new)", fontsize=8.2, color=TEAL, ha="right", va="center", zorder=5)

    # ---- GAP BETWEEN TIERS ----
    y_gut = 0.332
    ax.plot([0.836, 0.836, 0.304], [0.365, y_gut, y_gut], color=SLATE, lw=1.25, zorder=6)
    arrow(ax, 0.304, y_gut, 0.304, 0.296, col=SLATE, lw=1.25, ms=8.0, z=8)
    ax.text(
        0.570, y_gut, r"Converged Flow $\boldsymbol{\theta}_{K_{\mathrm{u}}}$",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=SLATE,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#94A3B8", lw=0.65, alpha=1.0), zorder=10,
    )

    # ---- BOTTOM TIER (y = 0.006 to 0.294) ----
    y_bot0, h_bot = 0.006, 0.288
    rbox(ax, 0.004, y_bot0, 0.992, h_bot, fc=SLATE_BG, ec=SLATE, lw=0.95, rad=0.011, z=1)
    rbox(ax, 0.004, y_bot0 + h_bot - 0.056, 0.992, 0.056, fc=SLATE, ec=SLATE, lw=0.6, rad=0.009, z=2)
    ax.add_patch(Rectangle((0.004, y_bot0 + h_bot - 0.056), 0.992, 0.014, facecolor=SLATE, edgecolor="none", zorder=2))
    ax.text(0.500, y_bot0 + h_bot - 0.028, "Real-Time Execution: Direct Filter-Free Sampling (Mode A) & Onboard Adaptation (Mode B)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="white", zorder=3)

    rbox(ax, 0.012, 0.020, 0.204, 0.206, fc="white", ec=SLATE, lw=0.75, rad=0.007, z=3)
    ax.text(0.114, 0.202, "Sensor Input", ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK, zorder=4)
    ax.text(0.114, 0.162, r"$\boldsymbol{x} = \Omega(\boldsymbol{s})$", ha="center", va="center", fontsize=8.5, color=NAVY, fontweight="bold", zorder=4)
    ax.text(0.114, 0.122, "Sim: 312-D MetaDrive", ha="center", va="center", fontsize=8.2, color=MUTED, zorder=4)
    ax.text(0.114, 0.082, "Car: 344-D LiDAR+RTK", ha="center", va="center", fontsize=8.2, color=MUTED, zorder=4)
    ax.text(0.114, 0.042, r"$\boldsymbol{z}_0 \sim \mathcal{N}(\boldsymbol{0},\boldsymbol{I})$", ha="center", va="center", fontsize=8.3, color=INK, zorder=4)

    rbox(ax, 0.236, 0.048, 0.136, 0.152, fc="#E0F2FE", ec=NAVY, lw=0.85, rad=0.007, z=3)
    ax.text(0.304, 0.174, "Trained Flow ODE", ha="center", va="center", fontsize=8.3, fontweight="bold", color=NAVY, zorder=4)
    ax.text(0.304, 0.124, r"$G_{\boldsymbol{\theta}_{K_{\mathrm{u}}}}(\boldsymbol{x},\boldsymbol{z}_0)$", ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold", zorder=4)
    ax.text(0.304, 0.074, "32-step RK4", ha="center", va="center", fontsize=8.2, color=MUTED, zorder=4)

    arrow(ax, 0.217, 0.124, 0.235, 0.124, col=SLATE, lw=1.05, ms=7.5, z=7)
    arrow(ax, 0.373, 0.154, 0.396, 0.180, col=NAVY, lw=1.05, ms=7.5, z=7)
    arrow(ax, 0.373, 0.098, 0.396, 0.072, col=TEAL, lw=1.05, ms=7.5, z=7)

    rbox(ax, 0.398, 0.138, 0.448, 0.088, fc="#EFF6FF", ec=ROYAL, lw=0.82, rad=0.007, z=3)
    ax.text(0.622, 0.200, r"Mode A (Sim): Direct Single-Pass $\boldsymbol{a} = G_{\boldsymbol{\theta}_{K_{\mathrm{u}}}}(\boldsymbol{x},\boldsymbol{z}_0)$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=ROYAL, zorder=4)
    ax.text(0.622, 0.160, "20 Hz Filter-Free  |  No Online Rollouts  |  No Safety Shield",
            ha="center", va="center", fontsize=8.2, color=MUTED, zorder=4)

    rbox(ax, 0.398, 0.020, 0.258, 0.104, fc="#ECFDF5", ec=TEAL, lw=0.82, rad=0.007, z=3)
    ax.text(0.527, 0.102, "Mode B (Jetson Orin GPU)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=TEAL, zorder=4)
    ax.text(0.527, 0.069, "CUDA Graphs: 16-Step MMD", ha="center", va="center", fontsize=8.2, color=INK, zorder=4)
    ax.text(0.527, 0.037, r"98.8 ms (20.7$\times$ CPU, 0.0 err.)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#065F46", zorder=4)

    arrow(ax, 0.657, 0.072, 0.674, 0.072, col=TEAL, lw=1.05, ms=7.0, z=7)

    rbox(ax, 0.676, 0.020, 0.170, 0.104, fc="white", ec=TEAL, lw=0.80, rad=0.007, z=3)
    ax.text(0.761, 0.102, "Decoupled CPU", ha="center", va="center", fontsize=8.3, fontweight="bold", color=NAVY, zorder=4)
    ax.text(0.761, 0.069, "10 Hz Pure-Track", ha="center", va="center", fontsize=8.2, color=INK, zorder=4)
    ax.text(0.761, 0.037, "IPOPT MPC (No CBF)", ha="center", va="center", fontsize=8.2, color=MUTED, zorder=4)

    arrow(ax, 0.847, 0.180, 0.870, 0.146, col=ROYAL, lw=0.95, ms=7.0, z=7)
    arrow(ax, 0.847, 0.072, 0.870, 0.094, col=TEAL, lw=0.95, ms=7.0, z=7)

    rbox(ax, 0.872, 0.020, 0.116, 0.206, fc="white", ec=SLATE, lw=0.78, rad=0.007, z=3)
    draw_suv_icon(ax, 0.930, 0.152, scale=1.00)
    ax.text(0.930, 0.080, "Autonomous", ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK, zorder=5)
    ax.text(0.930, 0.042, "Vehicle / Sim", ha="center", va="center", fontsize=8.2, color=MUTED, zorder=5)

    _save(fig, V43_FIG / "fig_method/RBFlow_Framework.pdf", "fig02_RBFlow_Framework.png", tight=True, pad=0.010)


# =============================================================================
# NEW FIG. 2 (was Fig. 3): Single-Column Episode Return Curve + 2-Row Bottom Legend
# =============================================================================
def build_fig3():
    rb1m_curves = _load_curves("route2_1m", "rbflow")
    base_rows = list(csv.DictReader((REPO / "configs/baselines_ref/learning_all_measured_DEV.csv").open()))
    # Ordered so ncol=5 fills 2 balanced rows:
    # Row 1: RBFlow, DA-SAC, TD3-Lag, CFM, TD3
    # Row 2: SafeCFM, SAC, FCSRL, SAC-Lag
    baselines = [
        ("safecfm", "SafeCFM", "#D97706", "-.", 1.15, 7),
        ("dasac", "DA-SAC", "#2563EB", (0, (4, 1.5)), 1.10, 6),
        ("sac", "SAC", "#0284C7", (0, (2, 1.2)), 1.00, 3),
        ("TD3_LAG", "TD3-Lag", "#0F766E", "--", 1.20, 8),
        ("FCSRL_TD3_LAG", "FCSRL", "#7C3AED", (0, (3, 1, 1, 1)), 1.00, 4),
        ("cfm", "CFM", "#9333EA", (0, (5, 2)), 1.00, 2),
        ("saclag", "SAC-Lag", "#65A30D", (0, (1.2, 1.2)), 0.95, 1),
        ("TD3", "TD3", "#475569", ":", 1.10, 5),
    ]

    fig = plt.figure(figsize=(3.45, 2.04))
    ax_ret = fig.add_axes([0.160, 0.415, 0.818, 0.545])
    handles = []

    common_steps = sorted(set.intersection(*[{int(r["step"]) for r in c} for c in rb1m_curves]))
    xx_rb = np.array(common_steps, dtype=np.float64) / 1e6
    grid_rb = np.linspace(max(0.05, xx_rb.min()), xx_rb.max(), 240)
    ys = []
    for c in rb1m_curves:
        by_s = {int(r["step"]): float(r["dev_return"]) for r in c}
        y = np.array([by_s[s] for s in common_steps], dtype=np.float64)
        ys.append(PchipInterpolator(xx_rb, y)(grid_rb))
    arr = np.stack(ys, axis=0)
    m, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1)
    ax_ret.plot(grid_rb, m, color="#B91C1C", ls="-", lw=2.0, zorder=10)
    ax_ret.fill_between(grid_rb, m - sd, m + sd, color="#B91C1C", alpha=0.14, lw=0, zorder=9)
    handles.append(Line2D([0], [0], color="#B91C1C", ls="-", lw=2.0, label="RBFlow"))

    for code, label, color, ls, lw, zord in baselines:
        vals, xx = [], None
        for s in SEEDS:
            sel = sorted([r for r in base_rows if r["method"] == code and int(r["seed"]) == s], key=lambda r: float(r["clock"]))
            x = np.array([float(r["clock"]) for r in sel]) / 1e6
            y = np.array([float(r["mean_return"]) for r in sel])
            if xx is None:
                xx = x
            vals.append(y)
        grid = np.linspace(xx.min(), xx.max(), 200)
        interp = np.stack([PchipInterpolator(xx, y)(grid) for y in vals], axis=0)
        mean, sd = interp.mean(axis=0), interp.std(axis=0, ddof=1)
        ax_ret.plot(grid, mean, color=color, ls=ls, lw=lw, zorder=zord)
        if code in ("TD3_LAG", "cfm", "safecfm"):
            ax_ret.fill_between(grid, mean - sd, mean + sd, color=color, alpha=0.06, lw=0, zorder=zord - 1)
        handles.append(Line2D([0], [0], color=color, ls=ls, lw=lw, label=label))

    ax_ret.set_xlim(0.05, 1.02)
    ax_ret.set_ylim(0, 265)
    ax_ret.set_xticks([0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_ret.set_yticks([0, 50, 100, 150, 200, 250])
    ax_ret.tick_params(labelsize=8.4, pad=1.6)
    ax_ret.set_xlabel(r"Environment steps ($\times 10^6$)", fontsize=8.8, labelpad=1.8)
    ax_ret.set_ylabel("Episode return", fontsize=8.8, labelpad=2.0)
    ax_ret.grid(True, color="#E2E8F0", lw=0.45)
    ax_ret.spines["top"].set_visible(False)
    ax_ret.spines["right"].set_visible(False)

    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.505, 0.008), ncol=5,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.96,
        fontsize=8.4, columnspacing=0.38, handlelength=0.88, handletextpad=0.16,
        borderpad=0.16, labelspacing=0.16,
    )
    _save(fig, V43_FIG / "fig_learning_all_online/fig3_learning_compact.pdf", "fig03_learning_compact.png", tight=True, pad=0.012)


# =============================================================================
# FIG. 4 & FIG. 5: Native IEEE Widths (3.45 x 1.72 in / 7.05 x 1.56 in, >=8.4 pt)
# =============================================================================
def build_fig4_and_fig5():
    lb = json.loads((REPO / "eval_results/hard_ood_90/hard_ood_90_leaderboard.json").read_text())
    hard_map = {m["method_key"]: m for m in lb["methods"]}
    abl_curves = {
        "rbflow_full": _load_curves("route2_500k", "rbflow"),
        "rbflow_base": _load_curves("main_500k", "rbflow"),
        "wcfm_eq17": _load_curves("clean_wcfm_500k", "wcfm_eq17"),
        "greedy": _load_curves("main_500k", "greedy"),
        "q_only": _load_curves("main_500k", "q_only"),
        "mismatch": _load_curves("main_500k", "mismatch"),
    }

    # ---------------- FIG. 4: Standalone Single-Column Hard-OOD (3.45 x 1.62 in) ----------------
    fig = plt.figure(figsize=(3.45, 1.62))
    ax_a = fig.add_axes([0.275, 0.220, 0.715, 0.755])

    ext_order = [
        ("rbflow_1m", "RBFlow (1M)", "#B91C1C"),
        ("rbflow_500k", "RBFlow (500k)", "#DC2626"),
        ("ext_dasac", "DA-SAC", "#2563EB"),
        ("ext_cfm", "CFM", "#7C3AED"),
        ("ext_safecfm", "SafeCFM", "#D97706"),
        ("ext_sac", "SAC", "#0284C7"),
        ("ext_saclag", "SAC-Lag", "#65A30D"),
        ("ext_td3", "TD3", "#475569"),
        ("ext_td3_lag", "TD3-Lag", "#0F766E"),
        ("ext_fcsrl_td3_lag", "FCSRL", "#6366F1"),
        ("ext_fisor", r"FISOR$^{\mathrm{off}}$", "#64748B"),
        ("ext_diffusion_bc", r"Diff.-BC$^{\mathrm{off}}$", "#94A3B8"),
    ]
    ys = np.arange(len(ext_order))[::-1]
    means, sds, cols, labels, cut_v, dbl_v, surp_v = [], [], [], [], [], [], []
    for k, lbl, col in ext_order:
        m = hard_map[k]
        means.append(m["ssr_mean"])
        sds.append(m["ssr_sd"])
        cols.append(col)
        labels.append(lbl)
        cut_v.append(m["by_subfamily"]["unseen_cutin_plus_brake"]["ssr_mean"])
        dbl_v.append(m["by_subfamily"]["unseen_double_dip_stopgo"]["ssr_mean"])
        surp_v.append(m["by_subfamily"]["unseen_surprise_deadstop"]["ssr_mean"])

    means_arr = np.asarray(means, dtype=float)
    sds_arr = np.asarray(sds, dtype=float)
    xerr_lo = np.minimum(sds_arr, means_arr)
    xerr_hi = np.minimum(sds_arr, 100.0 - means_arr)
    ax_a.barh(ys, means_arr, height=0.68, color=cols, alpha=0.83, edgecolor="#1E293B", lw=0.45, zorder=3)
    ax_a.errorbar(means_arr, ys, xerr=[xerr_lo, xerr_hi], fmt="none", ecolor="#0F172A", elinewidth=0.68, capsize=1.4, zorder=4)
    ax_a.scatter(cut_v, ys + 0.18, marker="o", s=13, facecolor="#FFFFFF", edgecolor="#B91C1C", lw=0.75, zorder=5, label="CutBrk")
    ax_a.scatter(dbl_v, ys, marker="s", s=12, facecolor="#FFFFFF", edgecolor="#0F766E", lw=0.75, zorder=5, label="DblDip")
    ax_a.scatter(surp_v, ys - 0.18, marker="^", s=13, facecolor="#FFFFFF", edgecolor="#1D4ED8", lw=0.75, zorder=5, label="SurpStp")

    for y_i, mv, is_ours in zip(ys, means, [True, True] + [False] * 10):
        ax_a.text(
            138.0, y_i, f"{mv + 1e-9:.1f}%", va="center", ha="right",
            fontsize=8.4, fontweight="bold" if is_ours else "normal",
            color="#991B1B" if is_ours else "#0F172A", zorder=6,
        )

    ax_a.axhline(ys[1] - 0.5, color="#94A3B8", ls="--", lw=0.75, zorder=2)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels(labels, fontsize=8.4)
    for idx_t in (0, 1):
        ax_a.get_yticklabels()[idx_t].set_fontweight("bold")
        ax_a.get_yticklabels()[idx_t].set_color("#991B1B")
    ax_a.set_xlim(0, 140)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.tick_params(axis="x", labelsize=8.4)
    ax_a.set_xlabel("Hard-OOD SSR [%]", fontsize=8.8, labelpad=1.8)
    ax_a.grid(axis="x", color="#E2E8F0", lw=0.45, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(
        loc="lower right", bbox_to_anchor=(0.755, 0.015), frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.96,
        fontsize=8.4, handletextpad=0.14, borderpad=0.16, labelspacing=0.12,
    )
    _save(fig, V43_FIG / "fig4_hard_ood_tie.pdf", "fig04_hard_ood_tie.png", tight=True, pad=0.012)

    # ---------------- FIG. 5: Wide Double-Column Two-Stage Ablation (7.05 x 1.48 in, >=8.4 pt) ----------------
    fig = plt.figure(figsize=(7.05, 1.48))
    ax_b = fig.add_axes([0.072, 0.308, 0.435, 0.502])
    ax_c = fig.add_axes([0.585, 0.265, 0.405, 0.595])

    abl_bars = [
        ("mismatch_500k", "Mismatch", "#7C3AED"),
        ("wcfm_eq17_500k", "W-CFM", "#D97706"),
        ("q_only_500k", "Q-only", "#64748B"),
        ("greedy_500k", "Greedy", "#2563EB"),
        ("rbflow_wo_stab_500k", "Base", "#0F766E"),
        ("rbflow_500k", "Full (500k)", "#DC2626"),
        ("rbflow_1m", "Full (1M)", "#991B1B"),
    ]
    xs = np.arange(len(abl_bars))
    b_m = np.array([hard_map[k]["ssr_mean"] for k, _, _ in abl_bars], dtype=float)
    b_s = np.array([hard_map[k]["ssr_sd"] for k, _, _ in abl_bars], dtype=float)
    b_c = [c for _, _, c in abl_bars]
    b_l = [l for _, l, _ in abl_bars]

    yerr_lo = np.minimum(b_s, b_m)
    yerr_hi = np.minimum(b_s, 100.0 - b_m)

    ax_b.axvspan(-0.48, 4.46, color="#F1F5F9", alpha=0.72, zorder=0)
    ax_b.axvspan(4.54, 6.48, color="#FEF2F2", alpha=0.76, zorder=0)
    ax_b.axvline(4.5, color="#991B1B", ls="--", lw=0.85, zorder=2)
    ax_b.bar(xs, b_m, width=0.60, color=b_c, alpha=0.88, edgecolor="#1E293B", lw=0.50, zorder=3)
    ax_b.errorbar(xs, b_m, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#0F172A", elinewidth=0.72, capsize=2.0, zorder=4)

    for xi, mv, col in zip(xs, b_m, b_c):
        ax_b.text(
            xi, 5.0 if mv < 32 else 7.5, f"{mv + 1e-9:.1f}",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold",
            color="#FFFFFF", zorder=6,
            bbox=dict(boxstyle="round,pad=0.06", facecolor=col, edgecolor="none", alpha=0.92),
        )

    ax_b.text(
        1.82, 1.03, "Stage 1: Same Base (100k, no stab.)", ha="center", va="bottom",
        transform=ax_b.get_xaxis_transform(),
        fontsize=8.4, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.50),
        zorder=7, clip_on=False,
    )
    ax_b.text(
        5.58, 1.03, "Stage 2 (+Res.+Anc.)", ha="center", va="bottom",
        transform=ax_b.get_xaxis_transform(),
        fontsize=8.4, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#FCA5A5", lw=0.50),
        zorder=7, clip_on=False,
    )

    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(b_l, fontsize=8.5, rotation=24, ha="right", rotation_mode="anchor")
    for idx_t in (4, 5, 6):
        ax_b.get_xticklabels()[idx_t].set_fontweight("bold")
    ax_b.get_xticklabels()[5].set_color("#991B1B")
    ax_b.get_xticklabels()[6].set_color("#991B1B")
    ax_b.set_ylim(0, 108)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.tick_params(axis="y", labelsize=8.4)
    ax_b.set_ylabel("Hard-OOD SSR [%]", fontsize=8.8, labelpad=1.6)
    ax_b.set_title("(a) Two-Stage Hard-OOD Ablation", fontsize=9.0, pad=16.5, fontweight="bold")
    ax_b.grid(axis="y", color="#E2E8F0", lw=0.45, zorder=1)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    c_styles = [
        ("rbflow_full", "RBFlow (Full)", "#B91C1C", "-", 1.75, 10),
        ("rbflow_base", "RBFlow (Base)", "#0F766E", "--", 1.35, 8),
        ("wcfm_eq17", "Weighted-CFM", "#D97706", "-.", 1.35, 7),
        ("greedy", "Greedy", "#2563EB", ":", 1.25, 6),
        ("q_only", "Q-only", "#64748B", (0, (3, 1.2)), 1.15, 5),
        ("mismatch", "Mismatch", "#7C3AED", (0, (1.2, 1.2)), 1.10, 4),
    ]
    for key, lbl, col, ls, lw, zord in c_styles:
        curves = abl_curves[key]
        steps = sorted(set.intersection(*[{int(r["step"]) for r in c if int(r["step"]) <= 500000} for c in curves]))
        xx = np.array(steps, dtype=np.float64) / 1e6
        grid = np.linspace(xx.min(), xx.max(), 160)
        ys_c = []
        for c in curves:
            by_s = {int(r["step"]): float(r["dev_ssr"]) for r in c}
            y = np.array([by_s[s] for s in steps], dtype=np.float64)
            ys_c.append(PchipInterpolator(xx, y)(grid))
        arr = np.stack(ys_c, axis=0)
        m, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1)
        ax_c.plot(grid, m, color=col, ls=ls, lw=lw, zorder=zord, label=lbl)
        if key in ("rbflow_full", "wcfm_eq17"):
            ax_c.fill_between(grid, np.clip(m - sd, 0, 100), np.clip(m + sd, 0, 100), color=col, alpha=0.11, lw=0, zorder=zord - 1)

    ax_c.set_xlim(0.05, 0.51)
    ax_c.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax_c.set_ylim(0, 106)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.tick_params(labelsize=8.4)
    ax_c.set_xlabel(r"Environment steps ($\times 10^6$)", fontsize=8.8, labelpad=1.8)
    ax_c.set_ylabel("DEV SSR [%]", fontsize=8.8, labelpad=1.6)
    ax_c.set_title("(b) Sample Efficiency (0–500k Steps)", fontsize=9.0, pad=4.0, fontweight="bold")
    ax_c.grid(True, color="#E2E8F0", lw=0.45)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(
        loc="lower right", ncol=2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=8.4, columnspacing=0.55, handlelength=1.15, handletextpad=0.25,
        borderpad=0.18, labelspacing=0.12,
    )

    _save(fig, V43_FIG / "fig5_ablation_tie.pdf", "fig05_ablation_tie.png", tight=True, pad=0.012)


# =============================================================================
# FIG. 6: Multi-Horizon Risk Discrimination & Calibration (7.05 x 1.66 in native, >=8.4 pt)
# =============================================================================
def _extract_pr_curves_from_svg(svg_path: Path):
    tree = ET.parse(svg_path)
    root = tree.getroot()
    ns = {"svg": "http://www.w3.org/2000/svg"}
    ax1 = root.find(".//svg:g[@id='axes_1']", ns)
    p2 = ax1.find("svg:g[@id='patch_2']/svg:path", ns).attrib["d"]
    coords = np.array([(float(x), float(y)) for x, y in re.findall(r'[ML]\s*([-\d\.]+)\s+([-\d\.]+)', p2)])
    xmin, xmax = coords[:, 0].min(), coords[:, 0].max()
    ymin, ymax = coords[:, 1].min(), coords[:, 1].max()

    keys = ["Ours_1.0s", "Ours_1.5s", "Ours_2.0s", "THW_2.0s", "TTC_2.0s", "RAC_2.0s", "PF_2.0s"]
    out = {}
    for k, lid in zip(keys, range(30, 37)):
        d = ax1.find(f"svg:g[@id='line2d_{lid}']/svg:path", ns).attrib["d"]
        pts = np.array([(float(x), float(y)) for x, y in re.findall(r'[ML]\s*([-\d\.]+)\s+([-\d\.]+)', d)])
        r = (pts[:, 0] - xmin) / (xmax - xmin)
        p = 1.02 - (pts[:, 1] - ymin) / (ymax - ymin) * (1.02 - 0.24)
        out[k] = (np.clip(r, 0.0, 1.0), np.clip(p, 0.0, 1.02))
    return out


def build_fig6():
    summary = json.loads((V8_DATA / "five_method_v8_3scen_summary.json").read_text())
    pr_curves = _extract_pr_curves_from_svg(V8_SVG)

    METHOD_COLORS = {
        "Ours_1.0s": "#99386B", "Ours_1.5s": "#C45B8E", "Ours_2.0s": "#6D1F49",
        "Ours": "#99386B", "RAC": "#C68B24", "THW": "#5BA3C2", "TTC": "#2E6EA5", "PF": "#2F8872",
    }

    fig = plt.figure(figsize=(7.05, 1.98))
    ax0 = fig.add_axes([0.068, 0.390, 0.252, 0.495])
    ax1 = fig.add_axes([0.402, 0.390, 0.246, 0.495])
    ax2 = fig.add_axes([0.730, 0.295, 0.232, 0.515], projection="polar")

    pr_specs = [
        ("Ours_1.0s", "Ours 1.0s", METHOD_COLORS["Ours_1.0s"], "-",  1.85),
        ("Ours_1.5s", "Ours 1.5s", METHOD_COLORS["Ours_1.5s"], "-",  1.40),
        ("Ours_2.0s", "Ours 2.0s", METHOD_COLORS["Ours_2.0s"], "--", 1.60),
        ("THW_2.0s",  "THW",       METHOD_COLORS["THW"],       "-.", 1.35),
        ("TTC_2.0s",  "TTC",       METHOD_COLORS["TTC"],       (0, (4, 2)), 1.30),
        ("RAC_2.0s",  "RAC",       METHOD_COLORS["RAC"],       (0, (5, 1.8, 1, 1.8)), 1.35),
        ("PF_2.0s",   "PF",        METHOD_COLORS["PF"],        ":",  1.35),
    ]
    r_o2, p_o2 = pr_curves["Ours_2.0s"]
    prev2 = summary["horizons"]["2.0s"]["prevalence"]
    ax0.fill_between(r_o2, prev2, p_o2, color=METHOD_COLORS["Ours_1.0s"], alpha=0.07, zorder=1)
    pr_handles = {}
    for key, lbl, col, ls, lw in pr_specs:
        r, p = pr_curves[key]
        m_name, h_s = key.rsplit("_", 1)
        ap = summary["horizons"][h_s]["methods"][m_name]["auprc"]
        ln, = ax0.plot(r, p, color=col, ls=ls, lw=lw, label=f"{lbl} ({ap:.2f})", zorder=3)
        pr_handles[key] = ln
    ax0.axhline(prev2, color="#8E969E", ls=":", lw=0.85, zorder=2)
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(0.24, 1.02)
    ax0.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax0.set_yticks([0.3, 0.5, 0.7, 0.9, 1.0])
    ax0.tick_params(labelsize=8.4)
    ax0.set_xlabel("Recall", fontsize=8.8, labelpad=1.6)
    ax0.set_ylabel("Precision", fontsize=8.8, labelpad=1.8)
    ax0.set_title("(a) Precision–Recall curves", loc="left", fontsize=9.0, fontweight="bold", pad=4.0)
    ax0.grid(True, color="#E2E8F0", lw=0.45)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # 2-row bottom legend below (a): Row 1 = Ours 1.0s / 1.5s / 2.0s; Row 2 = THW / TTC / RAC / PF
    blank_h = Line2D([], [], ls="none", marker="", label="")
    leg_a_handles = [
        pr_handles["Ours_1.0s"], pr_handles["THW_2.0s"],
        pr_handles["Ours_1.5s"], pr_handles["TTC_2.0s"],
        pr_handles["Ours_2.0s"], pr_handles["RAC_2.0s"],
        blank_h,                 pr_handles["PF_2.0s"],
    ]
    fig.legend(
        handles=leg_a_handles, loc="lower left", bbox_to_anchor=(0.012, 0.004), ncol=4,
        fontsize=8.4, columnspacing=0.42, handlelength=0.92, handletextpad=0.18,
        labelspacing=0.12, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        framealpha=0.96, borderpad=0.15,
    )

    ax1.plot([0, 1], [0, 1], color="#7A848E", ls="--", lw=1.0, zorder=1)
    cal_specs = [
        ("1.0s", "1.0s", "#99386B", "o", -0.007),
        ("1.5s", "1.5s", "#2E6EA5", "s",  0.000),
        ("2.0s", "2.0s", "#C68B24", "^",  0.007),
    ]
    for h_s, lbl, col, mk, x_off in cal_specs:
        cinfo = summary["calibration"][h_s]
        bins = [b for b in cinfo["bins"] if b["n"] >= 15]
        xs = np.array([b["mean_pred"] for b in bins])
        ys = np.array([b["obs_freq"] for b in bins])
        ylo = np.maximum(0.0, ys - np.array([b["ci_lower"] for b in bins]))
        yhi = np.maximum(0.0, np.array([b["ci_upper"] for b in bins]) - ys)
        ax1.plot(xs, ys, color=col, lw=1.4, alpha=0.92, zorder=3,
                 label=f"{lbl}: ECE {cinfo['ece']:.3f}")
        ax1.errorbar(np.clip(xs + x_off, 0.01, 0.99), ys, yerr=[ylo, yhi], fmt=mk, color=col,
                     mfc=col, mec="white", mew=0.5, ms=4.2, capsize=1.8, lw=0.85, zorder=4)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.tick_params(labelsize=8.4)
    ax1.set_xlabel("Predicted hazard probability", fontsize=8.8, labelpad=1.6)
    ax1.set_ylabel("Observed frequency", fontsize=8.8, labelpad=1.8)
    ax1.set_title("(b) Multi-horizon calibration", loc="left", fontsize=9.0, fontweight="bold", pad=4.0)
    ax1.grid(True, color="#E2E8F0", lw=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper left", fontsize=8.4, handlelength=1.05, handletextpad=0.22, labelspacing=0.10,
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, borderpad=0.14,
    )

    axes_specs = [
        ("car_following_emergency_braking", "1.0s", "Follow\n(1.0s)"),
        ("dynamic_cut_in",                  "1.0s", "Cut-In\n(1.0s)"),
        ("pedestrian_crossing",             "1.0s", "Ped.\n(1.0s)"),
        ("pedestrian_crossing",             "2.0s", "Ped.\n(2.0s)"),
        ("dynamic_cut_in",                  "2.0s", "Cut-In\n(2.0s)"),
        ("car_following_emergency_braking", "2.0s", "Follow\n(2.0s)"),
    ]
    angles = np.linspace(0, 2 * np.pi, len(axes_specs), endpoint=False)
    angles_closed = np.r_[angles, angles[0]]
    ax2.set_theta_offset(np.pi / 2.0)
    ax2.set_theta_direction(-1)
    ax2.spines["polar"].set_visible(False)
    ax2.grid(False)
    ax2.set_xticks([])
    ax2.set_yticks([])

    def map_r(val):
        return np.clip((np.asarray(val) - 0.50) / 0.50, 0.04, 1.0)

    for lv in [0.60, 0.75, 0.90, 1.00]:
        rr = map_r(lv)
        ax2.plot(angles_closed, np.full_like(angles_closed, rr),
                 color="#CFD7DF" if lv < 1.0 else "#9BA6B2",
                 lw=0.68 if lv < 1.0 else 0.90, ls="--" if lv < 1.0 else "-", zorder=1)
    for ang in angles:
        ax2.plot([ang, ang], [0.0, 1.0], color="#DCE2E8", lw=0.65, zorder=1)
    for idx, (_, _, sp_lbl) in enumerate(axes_specs):
        ang = angles[idx]
        deg = (np.degrees(ang)) % 360
        ha = "center" if idx in (0, 3) else ("left" if 0 < deg < 180 else "right")
        va = "bottom" if idx == 0 else ("top" if idx == 3 else "center")
        ax2.text(ang, 1.11, sp_lbl, fontsize=8.4, color="#1E293B", ha=ha, va=va, linespacing=0.94, zorder=7)

    radar_methods = [
        ("PF",   METHOD_COLORS["PF"],   ":",  1.20, 0.04),
        ("TTC",  METHOD_COLORS["TTC"],  "--", 1.25, 0.04),
        ("THW",  METHOD_COLORS["THW"],  "-.", 1.30, 0.05),
        ("RAC",  METHOD_COLORS["RAC"],  (0, (4, 1.6)), 1.40, 0.07),
        ("Ours", METHOD_COLORS["Ours"], "-",  2.05, 0.18),
    ]
    for m_name, col, ls, lw, fill_a in radar_methods:
        vals = [summary["by_scenario"][sk][hs]["methods"][m_name]["auroc"] for sk, hs, _ in axes_specs]
        rr = map_r(vals)
        rr_c = np.r_[rr, rr[0]]
        ax2.fill(angles_closed, rr_c, color=col, alpha=fill_a, zorder=2 if m_name != "Ours" else 4)
        ax2.plot(angles_closed, rr_c, color=col, ls=ls, lw=lw, label=m_name, zorder=3 if m_name != "Ours" else 5)
        if m_name in ("Ours", "RAC"):
            ax2.scatter(angles, rr, s=18 if m_name == "Ours" else 13,
                        facecolor=col, edgecolor="white", linewidths=0.55, zorder=6)
    ax2.set_ylim(0.0, 1.15)
    fig.text(0.704, 0.918, "(c) Scenario–horizon AUROC", fontsize=9.0, fontweight="bold", ha="left", va="bottom", color="#0F172A")
    handles_r, labels_r = ax2.get_legend_handles_labels()
    fig.legend(
        handles_r[::-1], labels_r[::-1], loc="lower right", bbox_to_anchor=(0.992, 0.004),
        ncol=5, fontsize=8.4, columnspacing=0.34, handlelength=0.80, handletextpad=0.15,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.96, borderpad=0.15,
    )

    _save(fig, V43_FIG / "fig_risk_identification/fig6_risk_quant_overview.pdf", "fig06_risk_quant_overview.png", tight=True, pad=0.012)


# =============================================================================
# FIG. 7 (was Fig. 6): Microscopic Case Study (7.08 x 2.94 in, bold vectors + >=8pt!)
# =============================================================================
def build_fig7():
    pkgA = json.loads((V8_DATA / "caseA_dynamic_cutin.json").read_text())
    pkgB = json.loads((V8_DATA / "caseB_pedestrian.json").read_text())
    pkgA["png_path"] = str(V41_SIM / "v8_scenes/caseA_dynamic_cutin_ortho.png")
    pkgB["png_path"] = str(V41_SIM / "v8_scenes/caseB_pedestrian_ortho.png")

    ACTION_PALETTE_4 = ["#C43B39", "#D97A1E", "#6F4296", "#16825D"]

    def _short_tag(label_str: str) -> str:
        m = {
            "Accelerate": "Accel", "Keep speed": "Keep", "Swerve right": "Swerve",
            "Hard swerve": "Swerve", "Smooth brake": "Brake", "In-lane brake": "Brake", "Mild brake": "Mild",
        }
        return m.get(label_str, label_str.split()[0])

    def _rotated_rect(cx, cy, heading, length, width):
        hl, hw = length * 0.5, width * 0.5
        corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
        c, s = math.cos(heading), math.sin(heading)
        return corners @ np.array([[c, -s], [s, c]]).T + np.array([cx, cy])

    def _draw_ped(ax, x, y, alpha=1.0, is_t0=True, z_base=5.0, scale=1.0):
        """Crisp upright walking-person pictogram with white halo so it reads immediately as a pedestrian."""
        col = "#B91C1C" if is_t0 else "#DC2626"
        halo = [pe.Stroke(linewidth=(3.4 if is_t0 else 2.5) * scale, foreground="white", alpha=min(0.96, alpha + 0.12)), pe.Normal()]
        # Head
        head = Ellipse((x, y + 0.56 * scale), 0.42 * scale, 0.42 * scale,
                       facecolor=col, edgecolor="white", lw=0.75 * scale, alpha=alpha, zorder=z_base + 0.4)
        ax.add_patch(head)
        # Torso
        ln_t, = ax.plot([x, x], [y + 0.34 * scale, y - 0.16 * scale],
                        color=col, lw=2.3 * scale, solid_capstyle="round", alpha=alpha, zorder=z_base + 0.2)
        ln_t.set_path_effects(halo)
        # Arms (walking stride)
        ln_a1, = ax.plot([x, x - 0.36 * scale], [y + 0.24 * scale, y - 0.04 * scale],
                         color=col, lw=1.65 * scale, solid_capstyle="round", alpha=alpha, zorder=z_base + 0.1)
        ln_a2, = ax.plot([x, x + 0.36 * scale], [y + 0.24 * scale, y + 0.04 * scale],
                         color=col, lw=1.65 * scale, solid_capstyle="round", alpha=alpha, zorder=z_base + 0.1)
        ln_a1.set_path_effects(halo)
        ln_a2.set_path_effects(halo)
        # Striding legs
        ln_l1, = ax.plot([x, x - 0.30 * scale], [y - 0.15 * scale, y - 0.62 * scale],
                         color=col, lw=1.85 * scale, solid_capstyle="round", alpha=alpha, zorder=z_base + 0.1)
        ln_l2, = ax.plot([x, x + 0.32 * scale], [y - 0.15 * scale, y - 0.58 * scale],
                         color=col, lw=1.85 * scale, solid_capstyle="round", alpha=alpha, zorder=z_base + 0.1)
        ln_l1.set_path_effects(halo)
        ln_l2.set_path_effects(halo)

    def _draw_scene(ax, pkg, is_pedestrian=False, title_text=None):
        raw_img = Image.open(pkg["png_path"]).convert("RGB")
        ego = pkg["actors_t0"][0]
        ex, ey = ego["pos"]
        cands = pkg["candidates"]

        x_lo, x_hi = 28.05, 51.45
        y_lo, y_hi = (-2.60, 6.10) if not is_pedestrian else (-2.35, 6.35)
        cropped, ext = _crop_ortho_image(raw_img, pkg["camera"]["extent"], (x_lo, x_hi, y_lo, y_hi))

        if is_pedestrian and len(pkg["actors_t0"]) > 1:
            arr_im = np.array(cropped)
            H_im, W_im, _ = arr_im.shape
            px_ped, py_ped = pkg["actors_t0"][1]["pos"]
            c0 = max(0, int(round((px_ped - 0.65 - ext[0]) / (ext[1] - ext[0]) * W_im)))
            c1 = min(W_im, int(round((px_ped + 0.65 - ext[0]) / (ext[1] - ext[0]) * W_im)))
            r0 = max(0, int(round((ext[3] - 6.33) / (ext[3] - ext[2]) * H_im)))
            r1 = min(H_im, int(round((ext[3] - 5.05) / (ext[3] - ext[2]) * H_im)))
            shift_px = int(round((px_ped - 3.0 - ext[0]) / (ext[1] - ext[0]) * W_im)) - int(round((px_ped - ext[0]) / (ext[1] - ext[0]) * W_im))
            if c0 + shift_px >= 0 and c1 > c0 and r1 > r0:
                src = arr_im[r0:r1, c0 + shift_px:c1 + shift_px].copy()
                w_p = c1 - c0
                alpha_x = np.ones((1, w_p, 1), dtype=float)
                f_w = min(5, w_p // 3)
                if f_w > 0:
                    alpha_x[0, :f_w, 0] = np.linspace(0.0, 1.0, f_w)
                    alpha_x[0, -f_w:, 0] = np.linspace(1.0, 0.0, f_w)
                arr_im[r0:r1, c0:c1] = np.clip(alpha_x * src + (1.0 - alpha_x) * arr_im[r0:r1, c0:c1], 0, 255).astype(np.uint8)
                cropped = Image.fromarray(arr_im)

        ax.imshow(cropped, extent=ext, interpolation="lanczos", aspect="equal")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#8E99A4")
            ax.spines[sp].set_linewidth(0.75)

        npc_list = [c["npc_future"] for c in cands if c.get("npc_future")]
        npc_fut = max(npc_list, key=len) if npc_list else None
        event_actor = pkg["actors_t0"][1] if len(pkg["actors_t0"]) > 1 else None

        if npc_fut and event_actor:
            npts = np.asarray(npc_fut, dtype=float)
            if not is_pedestrian:
                actor_col = "#E68624"
                for s_i, al in ((13, 0.28), (26, 0.18)):
                    if s_i < len(npts):
                        nx, ny, nh = npts[s_i]
                        if ext[0] + 1.2 < nx < ext[1] - 1.2:
                            ax.add_patch(Polygon(_rotated_rect(nx, ny, nh, event_actor["length"], event_actor["width"]),
                                                 closed=True, facecolor=actor_col, edgecolor="white", lw=0.85, ls="--", alpha=al, zorder=4))
                n_vis = npts[(npts[:, 0] >= ext[0] + 0.3) & (npts[:, 0] <= ext[1] - 0.5)]
                if len(n_vis) >= 3:
                    ln_n, = ax.plot(n_vis[:-1, 0], n_vis[:-1, 1], color=actor_col, ls=(0, (3.2, 2.0)), lw=1.55, zorder=4.5)
                    ln_n.set_path_effects([pe.Stroke(linewidth=2.7, foreground="white", alpha=0.85), pe.Normal()])
                    arr_n = FancyArrowPatch(n_vis[-3, :2], n_vis[-1, :2], arrowstyle="-|>", mutation_scale=8.8, lw=1.5, color=actor_col, shrinkA=0, shrinkB=0, zorder=4.6)
                    arr_n.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white", alpha=0.85), pe.Normal()])
                    ax.add_patch(arr_n)
            else:
                px0, py0 = event_actor["pos"]
                y_vis_end, corr_w = 1.65, 1.48
                ax.add_patch(Rectangle((px0 - corr_w * 0.5, y_vis_end - 0.12), corr_w, (py0 + 0.45) - (y_vis_end - 0.12),
                                       facecolor="#FDE8E8", edgecolor="none", alpha=0.30, zorder=3.0))
                for sx in (-corr_w * 0.5, corr_w * 0.5):
                    ax.plot([px0 + sx, px0 + sx], [y_vis_end - 0.10, py0 + 0.42], color="#D9383A", lw=0.80, ls=(0, (3.2, 2.2)), alpha=0.78, zorder=3.2)
                ln_p, = ax.plot([px0, px0], [py0 - 0.55, y_vis_end + 0.25], color="#C92A2A", ls=(0, (3.0, 2.0)), lw=1.55, zorder=4.2)
                ln_p.set_path_effects([pe.Stroke(linewidth=2.8, foreground="white", alpha=0.90), pe.Normal()])
                arr_p = FancyArrowPatch((px0, y_vis_end + 0.62), (px0, y_vis_end - 0.05), arrowstyle="-|>", mutation_scale=9.5, lw=1.65, color="#C92A2A", shrinkA=0, shrinkB=0, zorder=4.8)
                arr_p.set_path_effects([pe.Stroke(linewidth=2.9, foreground="white", alpha=0.92), pe.Normal()])
                ax.add_patch(arr_p)
                # Walking-person ghost silhouettes + bold solid pedestrian at t=0
                _draw_ped(ax, px0, 3.65, alpha=0.48, is_t0=False, z_base=4.4, scale=0.88)
                _draw_ped(ax, px0, min(py0, 5.42), alpha=1.0, is_t0=True, z_base=6.4, scale=1.05)

        badge_xy_A = [(46.2, 2.05), (46.8, -1.65), (41.2, -1.85), (40.3, 1.75)]
        badge_xy_B = [(45.3, 3.65), (46.8, -1.15), (41.8, -1.55), (38.0, 4.35)]
        b_coords = badge_xy_B if is_pedestrian else badge_xy_A

        for idx in [0, 1, 2, 3]:
            c = cands[idx]
            col = ACTION_PALETTE_4[idx]
            raw_xy = c["rep_traj"]["ego_xy"]
            if is_pedestrian and idx == 2:
                raw_xy = raw_xy[:21]
            elif is_pedestrian and idx == 3:
                raw_xy = raw_xy[:20]
            pts = _smooth_traj_from_bumper(raw_xy, ego["pos"], ego["heading"], ego["length"], 1.9)
            if not is_pedestrian:
                if idx == 0: pts[:, 1] += np.linspace(0.0, 0.20, len(pts))
                elif idx == 1: pts[:, 1] -= np.linspace(0.0, 0.24, len(pts))
                elif idx == 3: pts[:, 1] += np.linspace(0.0, 0.26, len(pts))
            else:
                if idx == 0: pts[:, 1] -= np.linspace(0.0, 0.14, len(pts))
                elif idx == 2: pts[:, 1] -= np.linspace(0.0, 0.30, len(pts))
                elif idx == 3: pts[:, 1] += np.linspace(0.0, 0.24, len(pts))
            valid = (pts[:, 0] <= ext[1] - 0.45) & (pts[:, 1] >= ext[2] + 0.25) & (pts[:, 1] <= ext[3] - 0.25)
            pts = pts[valid] if valid.sum() >= 2 else pts[:2]
            is_safe = c["emp_2s"] < 0.35
            z_b = 7.2 if idx == 3 else (6.6 if is_safe else 5.2)
            line, = ax.plot(pts[:-1, 0], pts[:-1, 1], color=col, lw=2.1, solid_capstyle="round", zorder=z_b)
            line.set_path_effects([pe.Stroke(linewidth=3.6, foreground="white", alpha=0.92), pe.Normal()])
            if is_safe:
                arr = FancyArrowPatch(pts[-3] if len(pts) >= 3 else pts[-2], pts[-1],
                                      arrowstyle="-|>", mutation_scale=10.0, lw=2.1, color=col, shrinkA=0, shrinkB=0, zorder=z_b + 0.4)
                arr.set_path_effects([pe.Stroke(linewidth=3.5, foreground="white", alpha=0.92), pe.Normal()])
                ax.add_patch(arr)
            else:
                ax.scatter([pts[-1, 0]], [pts[-1, 1]], marker="X", s=42, color=col, edgecolors="white", linewidths=0.85, zorder=z_b + 0.5)
            anchor = pts[int(len(pts) * (0.72 if is_safe else 0.85))]
            ax.annotate(
                rf"$\boldsymbol{{a}}_{idx+1}$", xy=anchor, xytext=b_coords[idx],
                fontsize=8.6, fontweight="bold", color=col, ha="center", va="center", zorder=10,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec=col, lw=0.85, alpha=0.96),
                arrowprops=dict(arrowstyle="-", lw=0.75, color=col, shrinkA=1, shrinkB=2),
            )

        ego_tag_y = 5.32 if ey > 1.8 else -1.78
        ax.annotate(
            f"Ego ({ego['speed']:.1f} m/s)", xy=(ex, ey), xytext=(ex + 1.2, ego_tag_y),
            fontsize=8.4, fontweight="bold", color="#222B34", ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#3A4652", lw=0.85, alpha=0.96),
            arrowprops=dict(arrowstyle="-", lw=0.75, color="#3A4652", shrinkA=2, shrinkB=4),
        )
        if event_actor:
            ax_x, ax_y = event_actor["pos"]
            if not is_pedestrian:
                ax.annotate(
                    "Cut-in vehicle", xy=(ax_x, ax_y), xytext=(ax_x + 0.3, 5.25),
                    fontsize=8.4, fontweight="bold", color="#A84B10", ha="center", va="center", zorder=10,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#D97A1E", lw=0.85, alpha=0.96),
                    arrowprops=dict(arrowstyle="-", lw=0.75, color="#D97A1E", shrinkA=2, shrinkB=3),
                )
            else:
                ax.annotate(
                    f"Ped. ({event_actor['speed']:.1f} m/s)", xy=(ax_x - 0.60, min(ax_y, 5.42)), xytext=(ax_x - 5.3, 5.45),
                    fontsize=8.4, fontweight="bold", color="#B4232A", ha="center", va="center", zorder=10,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#D9383A", lw=0.85, alpha=0.96),
                    arrowprops=dict(arrowstyle="-", lw=0.80, color="#D9383A", shrinkA=2, shrinkB=2),
                )
        if title_text:
            ax.set_title(title_text, loc="left", fontsize=9.0, fontweight="bold", pad=3.8, color="#0F172A")

    def _draw_cdf(ax, pkg, title_text, show_xlabel=True):
        times = np.arange(1, 41) * 0.05
        ax.axhline(1.0, color="#DCE3EA", lw=0.65, ls=":", zorder=1)
        for idx, c in enumerate(pkg["candidates"]):
            col = ACTION_PALETTE_4[idx]
            pred = np.asarray(c["pred_cdf"], dtype=float)
            sd = np.asarray(c["pred_std"], dtype=float)
            emp = np.asarray(c["emp_cdf"], dtype=float)
            ax.fill_between(times, np.clip(pred - sd, 0.0, 1.0), np.clip(pred + sd, 0.0, 1.0), color=col, alpha=0.14, lw=0, zorder=2)
            ax.plot(times, pred, color=col, lw=1.7, ls="-", zorder=4, label=rf"$\boldsymbol{{a}}_{idx+1}$: {_short_tag(c['label'])}")
            ax.step(times, emp, where="post", color=col, lw=1.1, ls="--", alpha=0.78, zorder=3)
        ax.set_xlim(0.0, 2.0)
        # V46 FIX: Curves strictly lie in [0.0, 1.0]; top sky [1.06, 1.38] holds single-row legend with ZERO occlusion!
        ax.set_ylim(-0.04, 1.38)
        ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.tick_params(labelsize=8.4, pad=1.6)
        if show_xlabel:
            ax.set_xlabel("Horizon [s]", fontsize=8.8, labelpad=1.6)
        else:
            ax.set_xticklabels([])
        ax.set_ylabel("Cum. hazard", fontsize=8.8, labelpad=1.8)
        ax.set_title(title_text, loc="left", fontsize=9.0, fontweight="bold", pad=3.8, color="#0F172A")
        ax.grid(True, color="#E2E8F0", lw=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.50, 1.015), ncol=4,
            fontsize=8.3, columnspacing=0.40, handlelength=0.85, handletextpad=0.16,
            frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.96, borderpad=0.13,
        )

    fig_w, fig_h = 7.05, 3.24
    fig = plt.figure(figsize=(fig_w, fig_h))
    left_scene, w_scene = 0.006, 0.435
    h_row = (w_scene * fig_w) * (8.70 / 23.40) / fig_h
    left_cdf, w_cdf = 0.538, 0.452
    bot_r2, bot_r1 = 0.172, 0.598

    ax_a = fig.add_axes([left_scene, bot_r1, w_scene, h_row])
    ax_b = fig.add_axes([left_cdf,   bot_r1, w_cdf,   h_row])
    ax_c = fig.add_axes([left_scene, bot_r2, w_scene, h_row])
    ax_d = fig.add_axes([left_cdf,   bot_r2, w_cdf,   h_row])

    _draw_scene(ax_a, pkgA, is_pedestrian=False, title_text="(a) Scenario A: Dynamic cut-in")
    _draw_cdf(ax_b, pkgA, title_text="(b) Survival CDFs (Cut-in)", show_xlabel=False)
    _draw_scene(ax_c, pkgB, is_pedestrian=True, title_text="(c) Scenario B: Pedestrian & curb")
    _draw_cdf(ax_d, pkgB, title_text="(d) Survival CDFs (Pedestrian)", show_xlabel=True)

    leg_handles = [
        Line2D([0], [0], color="#16825D", lw=2.1, marker=">", mfc="#16825D", mec="white", mew=0.5, ms=5.5, label="Safe yielding / braking"),
        Line2D([0], [0], color="#C43B39", lw=2.1, marker="X", mfc="#C43B39", mec="white", mew=0.5, ms=5.5, label="Collision / curb departure"),
        Line2D([0], [0], color="#99386B", lw=1.8, ls="-", label=r"Ours $\widehat{F}_h(\boldsymbol{x},\boldsymbol{a}_i)$ ($\pm 1\sigma$)"),
        Line2D([0], [0], color="#475569", lw=1.3, ls="--", label="Empirical hazard (GT)"),
    ]
    fig.legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 0.002),
        ncol=4, fontsize=8.4, columnspacing=0.80, handlelength=1.30, handletextpad=0.25,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", borderpad=0.16,
    )
    _save(fig, V43_FIG / "new-1118/fig6_two_scenarios_case_study.pdf", "fig07_two_scenarios_case_study.png", tight=True, pad=0.012)


# =============================================================================
# FIG. 8: Candidate Reallocation (3.45 x 1.94 in native, >=8.4 pt)
# =============================================================================
def build_fig8():
    audit_all = json.loads((V41_SIM / "candidate_tie_audit.json").read_text())
    all_stats, disc_stats = audit_all["all_36"], audit_all["conflict_20"]

    snap = json.loads((V41_SIM / "e3_native/snapshot_audit.json").read_text())
    img = np.asarray(Image.open(V41_SIM / "e3_native/parent_native.png").convert("RGB"))
    cx, cy = snap["camera"]["center"]
    fw, fh = snap["camera"]["film_width_m"], snap["camera"]["film_height_m"]
    x0, x1 = cx - fw / 2.0, cx + fw / 2.0

    ego, lead = snap["frame"]["ego"], snap["frame"]["obstacles"][0]
    ex, ey = ego["position"]
    lx, ly = lead["position"]
    ev, lv, L = float(np.linalg.norm(ego["velocity"])), float(np.linalg.norm(lead["velocity"])), float(ego["length"])

    active_risk_cmap = LinearSegmentedColormap.from_list(
        "safe_teal_to_crimson", ["#0D9488", "#14B8A6", "#38BDF8", "#F59E0B", "#DC2626", "#991B1B"]
    )

    fig = plt.figure(figsize=(3.45, 1.76))

    ax_a = fig.add_axes([0.02, 0.700, 0.96, 0.225])
    ax_a.imshow(img, extent=[x0, x1, cy + fh / 2.0, cy - fh / 2.0], origin="upper", interpolation="bicubic", zorder=1)
    ax_a.set_xlim(x0, x1)
    ax_a.set_ylim(8.45, 2.05)
    ax_a.set_aspect("equal")

    ef_x, lr_x, cal_y = ex + L / 2.0, lx - L / 2.0, 3.15
    ax_a.plot([ef_x, ef_x], [ey, cal_y - 0.18], color="white", lw=1.2, alpha=0.88, zorder=5)
    ax_a.plot([lr_x, lr_x], [ly, cal_y - 0.18], color="white", lw=1.2, alpha=0.88, zorder=5)
    ax_a.annotate("", xy=(lr_x, cal_y), xytext=(ef_x, cal_y),
                  arrowprops=dict(arrowstyle="<->,head_length=0.28,head_width=0.17", color="#FEF08A", lw=1.15), zorder=7)
    ax_a.text(0.5 * (ef_x + lr_x), cal_y + 0.12, "1.68 m", ha="center", va="center",
              fontsize=8.4, fontweight="bold", color="#991B1B",
              bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor="#DC2626", lw=0.65, alpha=0.95), zorder=8)
    ax_a.text(ex - 3.0, 7.15, f"Ego {ev:.2f} m/s", ha="center", va="center",
              fontsize=8.4, fontweight="bold", color="#0369A1",
              bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="#0284C7", lw=0.65, alpha=0.95), zorder=8)
    ax_a.text(lx + 2.9, 7.15, f"Lead {lv:.2f} m/s", ha="center", va="center",
              fontsize=8.4, fontweight="bold", color="#92400E",
              bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="#D97706", lw=0.65, alpha=0.95), zorder=8)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(0.68)
    ax_a.set_title("(a) Shared MetaDrive parent state", loc="center", pad=4.0, fontweight="bold", fontsize=8.8)

    b = np.load(V24_DATA / "9109_279_lead20.npz")
    ax_b = fig.add_axes([0.132, 0.285, 0.312, 0.305])
    cand, p_t, r_emp = b["candidates"], b["p_T"], 100.0 * b["empirical_risk"]
    ax_b.axhline(0.0, color="#94A3B8", ls="--", lw=0.6, zorder=1)
    ax_b.axvline(0.0, color="#E2E8F0", ls=":", lw=0.5, zorder=1)
    ax_b.scatter(cand[:, 0], cand[:, 1], s=400.0 / 64.0, facecolors="none", edgecolors="#64748B", linewidths=0.45, zorder=2)
    sc = ax_b.scatter(cand[:, 0], cand[:, 1], s=360.0 * p_t, c=r_emp, cmap=active_risk_cmap, vmin=35.0, vmax=80.0, edgecolors="white", linewidths=0.32, zorder=3)
    ax_b.set_xlim(-1.05, 1.05)
    ax_b.set_ylim(-1.05, 1.05)
    ax_b.set_xticks([-1, 0, 1])
    ax_b.set_yticks([-1, 0, 1])
    ax_b.tick_params(labelsize=8.4, pad=1.4)
    ax_b.set_xlabel(r"$a_{\mathrm{steer}}$", labelpad=0.5, fontsize=8.8)
    ax_b.set_ylabel(r"$a_{\mathrm{lon}}$", labelpad=0.2, fontsize=8.8)
    ax_b.set_title("(b) Candidate weights", pad=2.8, fontweight="bold", fontsize=8.8)

    cax_b = fig.add_axes([0.105, 0.088, 0.345, 0.030])
    cb = fig.colorbar(sc, cax=cax_b, orientation="horizontal", ticks=[35, 50, 65, 80])
    cb.ax.tick_params(labelsize=8.4, pad=1.0, length=1.8)
    cb.set_label("2-s hazard [%]", fontsize=8.5, labelpad=1.0)

    ax_c = fig.add_axes([0.598, 0.140, 0.394, 0.450])
    labels_m = ["Q-only", "Mismatch", "RBFlow"]
    keys_m = ["Q_only", "Mismatch", "RBFlow"]
    x_pos = np.arange(len(keys_m))
    w_bar = 0.35

    vals_all = [all_stats[f"{k}_q25"]["mean"] for k in keys_m]
    ci_all = [all_stats[f"{k}_q25"]["ci95"] for k in keys_m]
    vals_con = [disc_stats[f"{k}_q25"]["mean"] for k in keys_m]
    ci_con = [disc_stats[f"{k}_q25"]["ci95"] for k in keys_m]

    ax_c.axhline(25.0, color="#475569", ls="--", lw=0.80, zorder=2)
    ax_c.bar(x_pos - w_bar / 2, vals_all, width=w_bar, color=["#CBD5E1", "#CBD5E1", "#3B82F6"], edgecolor="#1E293B", lw=0.45, zorder=3)
    ax_c.bar(x_pos + w_bar / 2, vals_con, width=w_bar, color=["#64748B", "#64748B", "#1D4ED8"], edgecolor="#1E293B", lw=0.45, zorder=3)
    for idx in range(len(keys_m)):
        ax_c.errorbar(x_pos[idx] - w_bar / 2, vals_all[idx], yerr=[[vals_all[idx] - ci_all[idx][0]], [ci_all[idx][1] - vals_all[idx]]],
                      fmt="none", ecolor="#0F172A", elinewidth=0.68, capsize=1.8, zorder=4)
        ax_c.errorbar(x_pos[idx] + w_bar / 2, vals_con[idx], yerr=[[vals_con[idx] - ci_con[idx][0]], [ci_con[idx][1] - vals_con[idx]]],
                      fmt="none", ecolor="#0F172A", elinewidth=0.68, capsize=1.8, zorder=4)

    ax_c.text(x_pos[2] - w_bar / 2 - 0.16, ci_all[2][1] + 0.8, f"{vals_all[2] + 1e-9:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#2563EB")
    ax_c.text(x_pos[2] + w_bar / 2 + 0.08, ci_con[2][1] + 0.8, f"{vals_con[2] + 1e-9:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E3A8A")

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(labels_m, fontsize=8.4)
    ax_c.get_xticklabels()[2].set_fontweight("bold")
    ax_c.get_xticklabels()[2].set_color("#1D4ED8")
    ax_c.set_ylim(18.0, 86.0)
    ax_c.set_yticks([20, 40, 60, 80])
    ax_c.tick_params(axis="y", labelsize=8.4)
    ax_c.set_ylabel("Safe-Q25 [%]", labelpad=1.0, fontsize=8.8)
    ax_c.set_title("(c) Safe-quartile mass", pad=3.0, fontweight="bold", fontsize=8.8)
    ax_c.grid(axis="y", color="#E2E8F0", lw=0.45)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    leg_c = [
        Line2D([0], [0], color="#475569", ls="--", lw=0.85, label="Uniform (25%)"),
        Patch(facecolor="#3B82F6", edgecolor="#1E293B", lw=0.45, label="All 36 states"),
        Patch(facecolor="#1D4ED8", edgecolor="#1E293B", lw=0.45, label="Conflict 20"),
    ]
    ax_c.legend(
        handles=leg_c, loc="upper left", frameon=True, facecolor="white",
        edgecolor="#CBD5E1", framealpha=0.96, fontsize=8.4, borderpad=0.14,
        handlelength=0.90, handletextpad=0.22, labelspacing=0.10,
    )

    _save(fig, V43_FIG / "fig-new/fig7_candidate_compact.pdf", "fig08_candidate_compact.png", tight=True, pad=0.012)


# =============================================================================
# FIG. 9: Multi-Block SW1 Transfer (3.45 x 1.48 in native, >=8.4 pt)
# =============================================================================
def build_fig9():
    doc = json.loads((REPO / "eval_results/table6_sw1_transfer.json").read_text())
    tasks = doc["tasks"]
    b1, b8 = doc["aggregate"]["block_1"], doc["aggregate"]["block_8"]
    BLUE, ORANGE, CRIMSON = "#005A9C", "#D97706", "#C0392B"

    fig = plt.figure(figsize=(3.45, 1.48))
    ax1 = fig.add_axes([0.175, 0.245, 0.345, 0.605])
    ax2 = fig.add_axes([0.635, 0.245, 0.345, 0.605])
    x = np.array([0, 1, 2])
    x_lbls = ["Old", "1-blk", "8-blk"]

    for ax, pref, title, mmd_w, cfm_w in [
        (ax1, "fit", "(a) Fitted (128)", "6/6", "0/6"),
        (ax2, "hold", "(b) Held-out (64)", "5/6", "0/6"),
    ]:
        for r in tasks:
            ax.plot(x, [r[f"b1_{pref}_Old"], r[f"b1_{pref}_CFM"], r[f"b8_{pref}_CFM"]], color=ORANGE, ls="--", lw=0.6, alpha=0.28, zorder=2)
            ax.plot(x, [r[f"b1_{pref}_Old"], r[f"b1_{pref}_MMD"], r[f"b8_{pref}_MMD"]], color=BLUE, ls="-", lw=0.6, alpha=0.28, zorder=2)
        mean_mmd = [b1[f"{pref}_Old"], b1[f"{pref}_MMD"], b8[f"{pref}_MMD"]]
        mean_cfm = [b1[f"{pref}_Old"], b1[f"{pref}_CFM"], b8[f"{pref}_CFM"]]
        ax.plot(x, mean_cfm, color=CRIMSON, ls="--", marker="s", ms=4.2, lw=1.65, label=f"W-CFM ({cfm_w})", zorder=4)
        ax.plot(x, mean_mmd, color=BLUE, ls="-", marker="o", ms=4.4, lw=1.85, label=f"E-MMD ({mmd_w})", zorder=5)

        delta_pct = 100.0 * (mean_mmd[2] - mean_cfm[2]) / mean_cfm[2]
        halo = dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none", alpha=0.88)
        ax.annotate(f"{mean_cfm[2]:.4f}", xy=(2, mean_cfm[2]), xytext=(2.02, mean_cfm[2] + 0.012),
                    ha="right", va="bottom", fontsize=8.4, color=CRIMSON, fontweight="bold", bbox=halo, zorder=6)
        ax.annotate(f"{mean_mmd[2]:.4f}\n({delta_pct:.1f}%)", xy=(2, mean_mmd[2]), xytext=(2.02, mean_mmd[2] - 0.007),
                    ha="right", va="top", fontsize=8.4, linespacing=0.90, color=BLUE, fontweight="bold", bbox=halo, zorder=6)

        ax.set_xticks(x)
        ax.set_xticklabels(x_lbls, fontsize=8.4)
        ax.set_xlim(-0.22, 2.24)
        ax.set_ylim(-0.012, 0.192)
        ax.set_yticks([0.025, 0.075, 0.125])
        ax.tick_params(axis="y", labelsize=8.4)
        ax.set_xlabel(r"Blocks ($\rho=0.03$)", fontsize=8.8, labelpad=1.8)
        if pref == "fit":
            ax.set_ylabel(r"Mean SW1 $\downarrow$", fontsize=8.8, labelpad=1.6)
        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=3.5)
        ax.grid(True, linestyle=":", alpha=0.5, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
            framealpha=0.95, borderpad=0.12, handlelength=0.95, handletextpad=0.20,
            labelspacing=0.10, fontsize=8.4,
        )

    _save(fig, V43_FIG / "fig-new/fig8b_sw1_multiblock_tie.pdf", "fig09_sw1_multiblock.png", tight=True, pad=0.012)


# =============================================================================
# FIG. 10 & FIG. 11 (was Fig. 9 & 10): Real-Vehicle Field Validation (x_e, y_n, clipped!)
# =============================================================================
def _load_real_1124_data():
    sys.path.insert(0, str(REAL_KIT))
    from models import OnlineRBFlowController, load_flow_checkpoint, load_risk_checkpoint, sliced_wasserstein_1_2d

    EARTH_R = 6378137.0
    def load_jsonl(p: Path):
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    old_raw = load_jsonl(REAL_LOGS / "20261124_224552_old_flow_live/frames.jsonl")
    rb20_raw = load_jsonl(REAL_LOGS / "20261124_225908_rbflow_live/frames.jsonl")
    rb18_raw = load_jsonl(REAL_LOGS / "20261124_230737_rbflow_live/frames.jsonl")

    lon0 = float(old_raw[0]["pose"]["longitude"])
    lat0 = float(old_raw[0]["pose"]["latitude"])
    cos_lat = math.cos(math.radians(lat0))

    def enrich(frs):
        t0 = float(frs[0]["timestamp"])
        out = []
        for f in frs:
            g = dict(f)
            g["t_rel"] = float(f["timestamp"]) - t0
            g["E_m"] = math.radians(float(f["pose"]["longitude"]) - lon0) * EARTH_R * cos_lat
            g["N_m"] = math.radians(float(f["pose"]["latitude"]) - lat0) * EARTH_R
            out.append(g)
        return out

    old_f, rb20_f, rb18_f = enrich(old_raw), enrich(rb20_raw), enrich(rb18_raw)

    risk_model, _ = load_risk_checkpoint(str(REAL_KIT / "checkpoints/real_static_risk_head.pt"), device="cpu")
    old_flow, geom, _ = load_flow_checkpoint(str(REAL_KIT / "checkpoints/old_flow.pt"), device="cpu")
    ctrl = OnlineRBFlowController(old_flow, risk_model, geom, device="cpu", beta=20.0, eta=0.35, kappa=2.0, mmd_steps=16)

    fr16 = next(f for f in rb20_f if int(f["seq"]) == 16)
    obs = np.asarray(fr16["obs_344"], dtype=np.float32)
    res = ctrl.step(obs, mode="rbflow", include_probes=True)
    cands, r_hat, p_rb = res["old_particles"], res["candidates_risk"], res["p_star"]
    samp_old = ctrl.sample_independent(obs, n_samples=4096, head_params=None, seed=1016)
    samp_rb = ctrl.sample_independent(obs, n_samples=4096, head_params=res["updated_head_params"], seed=3016)

    rep_state = {
        "E_m": float(fr16["E_m"]), "N_m": float(fr16["N_m"]),
        "d_min_m": float(fr16["d_min_m"]), "v_ego": float(fr16["v_ego"]),
        "probe_curves": fr16["probe_risk_curves_40"], "exec_curve": fr16["risk_curve_selected_40"],
        "cands_64": cands, "cands_risk": r_hat, "p_star": p_rb,
        "samp_old_4096": samp_old, "samp_rb_4096": samp_rb,
        "sw1_old": sliced_wasserstein_1_2d(samp_old, cands, p_rb, n_projections=64),
        "sw1_rb": sliced_wasserstein_1_2d(samp_rb, cands, p_rb, n_projections=64),
        "mmd_old": float(fr16["mmd_before"]), "mmd_rb": float(fr16["mmd_after"]),
    }
    return old_f, rb20_f, rb18_f, rep_state


def build_fig10_and_fig11():
    old_frames, rb20_frames, rb18_frames, rep_state = _load_real_1124_data()

    def split_am(frs):
        auto = [f for f in frs if f.get("car_run_mode") == 1]
        man = [f for f in frs if f.get("car_run_mode") != 1]
        return auto, man

    old_a, old_m = split_am(old_frames)
    r20_a, r20_m = split_am(rb20_frames)
    r18_a, r18_m = split_am(rb18_frames)

    C_OLD, C_R20, C_R18, C_AMB = "#C0392B", "#1D4ED8", "#0F766E", "#D97706"

    # ===================== NEW FIG. 8 (was Fig. 10): 7.05 x 1.94 in, ALL legends outside below panels! =====================
    fig = plt.figure(figsize=(7.05, 1.94))
    ax1 = fig.add_axes([0.068, 0.390, 0.258, 0.495])
    ax2 = fig.add_axes([0.402, 0.390, 0.228, 0.495])
    ax3 = fig.add_axes([0.708, 0.390, 0.208, 0.495])
    cax3 = fig.add_axes([0.925, 0.390, 0.014, 0.495])

    ax1.axhspan(-1.5, 1.5, facecolor="#F1F5F9", edgecolor="none", zorder=0)
    ax1.axhspan(-1.95, -1.5, facecolor="#E2E8F0", edgecolor="none", zorder=0)
    ax1.axhline(-1.5, color="#475569", lw=1.2, zorder=1)
    ax1.axhline(0.0, color="#94A3B8", lw=0.75, ls=":", zorder=1)
    ax1.axhline(1.5, color="#64748B", lw=0.95, ls="--", zorder=1)
    ax1.add_patch(Rectangle((18.05, -0.55), 1.05, 1.10, facecolor="#FCA5A5", edgecolor="#991B1B", lw=1.1, alpha=0.92, zorder=4))
    ax1.text(18.58, -0.82, "Obstacle", ha="center", va="top", fontsize=8.4, color="#991B1B", fontweight="bold", zorder=6)

    oe_a, on_a = np.array([f["E_m"] for f in old_a]), np.array([f["N_m"] for f in old_a])
    r20e, r20n = np.array([f["E_m"] for f in r20_a]), np.array([f["N_m"] for f in r20_a])
    r18e, r18n = np.array([f["E_m"] for f in r18_a]), np.array([f["N_m"] for f in r18_a])

    ax1.plot(oe_a, on_a, color=C_OLD, lw=1.8, ls="--", label=r"Old ($\beta=0$)", zorder=5)
    if old_m:
        ax1.plot(np.r_[oe_a[-1], [f["E_m"] for f in old_m]], np.r_[on_a[-1], [f["N_m"] for f in old_m]], color=C_OLD, lw=1.1, ls=":", alpha=0.65, zorder=4)
    ax1.scatter([oe_a[-1]], [on_a[-1]], color=C_OLD, marker="X", s=44, edgecolors="white", lw=0.7, zorder=7)
    ax1.annotate(
        "Brake takeover", xy=(oe_a[-1], on_a[-1]), xytext=(7.2, -1.08),
        fontsize=8.4, color="#991B1B", fontweight="bold", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=C_OLD, lw=0.95), zorder=8,
    )

    ax1.plot(r20e, r20n, color=C_R20, lw=2.0, label=r"RBFlow ($\beta=20$)", zorder=6)
    ax1.scatter([r20e[-1]], [r20n[-1]], color="white", edgecolor=C_R20, marker="o", s=34, lw=1.4, zorder=7)
    ax1.plot(r18e, r18n, color=C_R18, lw=1.7, ls="-.", label=r"RBFlow ($\beta=18$)", zorder=5)
    ax1.scatter([r18e[-1]], [r18n[-1]], color="white", edgecolor=C_R18, marker="s", s=30, lw=1.3, zorder=7)
    ax1.scatter([rep_state["E_m"]], [rep_state["N_m"]], color="#F59E0B", edgecolor="#78350F", marker="*", s=78, lw=0.7, zorder=9, label="Probe frame")

    ax1.set_xlim(-0.5, 28.5)
    ax1.set_ylim(-1.85, 2.25)
    ax1.set_xticks([0, 5, 10, 15, 20, 25])
    ax1.set_yticks([-1.5, 0.0, 1.5])
    ax1.tick_params(labelsize=8.4)
    ax1.set_xlabel(r"Longitudinal $x_{\mathrm{e}}$ [m]", fontsize=8.8, labelpad=1.6)
    ax1.set_ylabel(r"Lateral $y_{\mathrm{n}}$ [m]", fontsize=8.8, labelpad=1.0)
    ax1.set_title("(a) Closed-loop trajectories", loc="left", fontsize=9.0, fontweight="bold", pad=3.5)
    ax1.grid(True, color="#E2E8F0", lw=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(
        h1, l1, loc="lower left", bbox_to_anchor=(0.008, 0.004), ncol=2,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.96,
        fontsize=8.3, columnspacing=0.35, handlelength=0.88, handletextpad=0.16,
        borderpad=0.13, labelspacing=0.12,
    )

    horizons = np.arange(1, 41) * 0.1
    pc = rep_state["probe_curves"]
    c_str, c_rgt = np.asarray(pc["straight"], dtype=float), np.asarray(pc["right_curb"], dtype=float)
    c_lft, c_brk = np.asarray(pc["left_bypass"], dtype=float), np.asarray(pc["brake"], dtype=float)
    c_exe = np.asarray(rep_state["exec_curve"], dtype=float)

    l_str, = ax2.plot(horizons, c_str, color=C_OLD, lw=1.75, ls="-", label=f"Straight ({c_str[-1]:.2f})")
    l_rgt, = ax2.plot(horizons, c_rgt, color=C_AMB, lw=1.55, ls="--", label=f"Curb ({c_rgt[-1]:.2f})")
    l_lft, = ax2.plot(horizons, c_lft, color=C_R18, lw=1.55, ls="-.", label=f"Bypass ({c_lft[-1]:.2f})")
    l_brk, = ax2.plot(horizons, c_brk, color="#64748B", lw=1.35, ls=":", label=f"Brake ({c_brk[-1]:.2f})")
    l_exe, = ax2.plot(horizons, c_exe, color=C_R20, lw=2.05, label=f"RBFlow ({c_exe[-1]:.3f})")
    ax2.fill_between(horizons, c_exe, c_str, color="#FECACA", alpha=0.22)
    ax2.text(0.14, 1.20, f"$d={rep_state['d_min_m']:.1f}$ m, $v={rep_state['v_ego']:.1f}$ m/s",
             ha="left", va="top", fontsize=8.4, color="#1E293B", zorder=7)
    ax2.set_xlim(0.0, 4.05)
    ax2.set_ylim(-0.04, 1.24)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_yticks([0.0, 0.5, 1.0])
    ax2.tick_params(labelsize=8.4)
    ax2.set_xlabel("Lookahead [s]", fontsize=8.8, labelpad=1.6)
    ax2.set_ylabel(r"Risk $\widehat{F}_h(\boldsymbol{x},\boldsymbol{a})$", fontsize=8.8, labelpad=1.0)
    ax2.set_title("(b) Predicted hazard", loc="left", fontsize=9.0, fontweight="bold", pad=3.5)
    ax2.grid(True, color="#E2E8F0", lw=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    # 2-row bottom legend cleanly below (b): Row 1 = Straight, Curb, Bypass; Row 2 = Brake, RBFlow
    leg2_handles = [l_str, l_brk, l_rgt, l_exe, l_lft]
    fig.legend(
        handles=leg2_handles, loc="lower center", bbox_to_anchor=(0.515, 0.004), ncol=3,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.96,
        fontsize=8.3, columnspacing=0.36, handlelength=0.88, handletextpad=0.16,
        borderpad=0.13, labelspacing=0.12,
    )

    s_old, s_rb = rep_state["samp_old_4096"][:1000], rep_state["samp_rb_4096"][:1000]
    cands, r_hat, p_star = rep_state["cands_64"], rep_state["cands_risk"], rep_state["p_star"]
    ax3.scatter(s_old[:, 0], s_old[:, 1], s=4.5, color="#EF4444", alpha=0.16, edgecolors="none", rasterized=True)
    ax3.scatter(s_rb[:, 0], s_rb[:, 1], s=5.0, color="#2563EB", alpha=0.24, edgecolors="none", rasterized=True)
    top_mask = p_star >= 0.005
    sc = ax3.scatter(
        cands[top_mask, 0], cands[top_mask, 1], s=18 + 300 * p_star[top_mask],
        c=r_hat[top_mask], cmap="RdYlGn_r", vmin=0.0, vmax=1.0, edgecolor="#0F172A", lw=0.65, zorder=6,
    )
    ax3.scatter(cands[~top_mask, 0], cands[~top_mask, 1], s=10, c=r_hat[~top_mask],
                cmap="RdYlGn_r", vmin=0.0, vmax=1.0, alpha=0.35, marker="x", zorder=4)

    mu_old, mu_rb = rep_state["samp_old_4096"].mean(axis=0), rep_state["samp_rb_4096"].mean(axis=0)
    ax3.annotate("", xy=(mu_rb[0], mu_rb[1]), xytext=(mu_old[0], mu_old[1]),
                 arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=1.6), zorder=8)
    ax3.scatter([mu_old[0]], [mu_old[1]], color=C_OLD, marker="D", s=26, edgecolor="white", lw=0.5, zorder=9)
    ax3.scatter([mu_rb[0]], [mu_rb[1]], color=C_R20, marker="D", s=28, edgecolor="white", lw=0.5, zorder=9)

    ax3.axvline(0.0, color="#94A3B8", lw=0.75, ls=":")
    ax3.set_xlim(-1.05, 1.08)
    # V46 FIX: All scatter points lie in [-1, 1]; top strip [1.08, 1.78] holds SW1/MMD2 cleanly with ZERO occlusion!
    ax3.set_ylim(-1.12, 1.78)
    ax3.set_xticks([-1.0, 0.0, 1.0])
    ax3.set_yticks([-1.0, 0.0, 1.0])
    ax3.tick_params(labelsize=8.4)
    ax3.set_xlabel(r"Lateral action $a_{\mathrm{lat}}$", fontsize=8.8, labelpad=1.6)
    ax3.set_ylabel(r"Longit. $a_{\mathrm{lon}}$", fontsize=8.8, labelpad=0.4)
    ax3.set_title("(c) Action distribution", loc="left", fontsize=9.0, fontweight="bold", pad=3.5)
    ax3.grid(True, color="#E2E8F0", lw=0.45)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    box_txt = (
        f"SW1: {rep_state['sw1_old']:.3f}$\\to${rep_state['sw1_rb']:.3f}\n"
        f"MMD$^2$: {rep_state['mmd_old']:.3f}$\\to${rep_state['mmd_rb']:.3f}"
    )
    ax3.text(0.50, 0.985, box_txt, transform=ax3.transAxes, va="top", ha="center", fontsize=8.3,
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#93C5FD", alpha=0.96), zorder=10)

    leg3 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#EF4444", alpha=0.65, markersize=4.8, label="Old Flow"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563EB", alpha=0.75, markersize=4.8, label="RBFlow"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#16A34A", markeredgecolor="#0F172A", markersize=5.0, label=r"$P^\star_{\boldsymbol{x},64}$"),
    ]
    fig.legend(
        handles=leg3, loc="lower right", bbox_to_anchor=(0.992, 0.022), ncol=3,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.96,
        fontsize=8.3, columnspacing=0.28, handletextpad=0.06, borderpad=0.13,
    )

    cb = fig.colorbar(sc, cax=cax3, ticks=[0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=8.4, pad=1.4)
    cb.set_label(r"Candidate $\widehat{R}_{\mathrm{T}}$", fontsize=8.8, labelpad=1.6)

    _save(fig, V43_FIG / "real_visual/fig9_real_analysis_tie.pdf", "fig10_real_analysis_tie.png", tight=True, pad=0.012)

    # ===================== FIG. 11: 7.05 x 1.24 in native, >=8.4 pt, EQUIDISTANT x-ticks [0, 7, 14, 21, 28]! =====================
    fig = plt.figure(figsize=(7.05, 1.24))
    ax_l = fig.add_axes([0.072, 0.285, 0.250, 0.455])
    ax_v = fig.add_axes([0.405, 0.285, 0.250, 0.455])
    ax_s = fig.add_axes([0.742, 0.285, 0.248, 0.455])

    series = [
        (r"Old Flow ($\beta=0$)", old_a, old_m, C_OLD, "--"),
        (r"RBFlow ($\beta=20$)", r20_a, r20_m, C_R20, "-"),
        (r"RBFlow ($\beta=18$)", r18_a, r18_m, C_R18, "-."),
    ]
    for ax in (ax_l, ax_v, ax_s):
        ax.axvspan(18.0, 19.1, facecolor="#FEE2E2", edgecolor="none", alpha=0.80, zorder=0)
        ax.set_xlim(0.0, 28.5)
        ax.set_xticks([0, 7, 14, 21, 28])
        ax.tick_params(labelsize=8.4)
        ax.set_xlabel(r"Longitudinal $x_{\mathrm{e}}$ [m]", fontsize=8.8, labelpad=1.6)
        ax.grid(True, color="#E2E8F0", lw=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for lbl, auto, man, col, ls in series:
        ax_l.plot([f["E_m"] for f in auto], [f["N_m"] for f in auto], color=col, lw=1.8, ls=ls, zorder=4, clip_on=True)
        if man:
            mx = [auto[-1]["E_m"]] + [f["E_m"] for f in man]
            my = [auto[-1]["N_m"]] + [f["N_m"] for f in man]
            ax_l.plot(mx, my, color=col, lw=1.25, ls=":", alpha=0.72, zorder=3, clip_on=True)
    ax_l.scatter([old_a[-1]["E_m"]], [old_a[-1]["N_m"]], color=C_OLD, marker="X", s=38, edgecolor="white", lw=0.6, zorder=6, clip_on=True)
    ax_l.scatter([r20_a[-1]["E_m"]], [r20_a[-1]["N_m"]], color="white", edgecolor=C_R20, marker="o", s=32, lw=1.3, zorder=6, clip_on=True)
    ax_l.scatter([r18_a[-1]["E_m"]], [r18_a[-1]["N_m"]], color="white", edgecolor=C_R18, marker="s", s=28, lw=1.2, zorder=6, clip_on=True)
    ax_l.axhline(0.0, color="#94A3B8", lw=0.7, ls=":", zorder=1)
    ax_l.text(17.3, 1.50, "Obstacle", ha="right", va="center", fontsize=8.4, color="#991B1B", fontweight="bold")
    ax_l.set_ylim(-0.65, 1.88)
    ax_l.set_yticks([-0.5, 0.5, 1.5])
    ax_l.set_ylabel(r"Lateral $y_{\mathrm{n}}$ [m]", fontsize=8.8, labelpad=1.0)
    ax_l.set_title("(a) Lateral position", loc="left", fontsize=9.0, fontweight="bold", pad=3.5)

    for lbl, auto, man, col, ls in series:
        ax_v.plot([f["E_m"] for f in auto], [f["v_ego"] for f in auto], color=col, lw=1.8, ls=ls, zorder=4, clip_on=True)
        if man:
            mx = [auto[-1]["E_m"]] + [f["E_m"] for f in man]
            mv = [auto[-1]["v_ego"]] + [f["v_ego"] for f in man]
            ax_v.plot(mx, mv, color=col, lw=1.25, ls=":", alpha=0.72, zorder=3, clip_on=True)
    ax_v.scatter([old_a[-1]["E_m"]], [old_a[-1]["v_ego"]], color=C_OLD, marker="X", s=38, edgecolor="white", lw=0.6, zorder=6, clip_on=True)
    ax_v.scatter([r20_a[-1]["E_m"]], [r20_a[-1]["v_ego"]], color="white", edgecolor=C_R20, marker="o", s=32, lw=1.3, zorder=6, clip_on=True)
    ax_v.scatter([r18_a[-1]["E_m"]], [r18_a[-1]["v_ego"]], color="white", edgecolor=C_R18, marker="s", s=28, lw=1.2, zorder=6, clip_on=True)
    ax_v.annotate(
        "Brake takeover", xy=(old_a[-1]["E_m"], old_a[-1]["v_ego"]), xytext=(8.2, 2.62),
        fontsize=8.4, color="#991B1B", fontweight="bold", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=C_OLD, lw=0.9), zorder=7,
    )
    ax_v.set_ylim(-0.1, 2.98)
    ax_v.set_yticks([0, 1, 2])
    ax_v.set_ylabel(r"Speed $v_{\mathrm{ego}}$ [m/s]", fontsize=8.8, labelpad=1.0)
    ax_v.set_title("(b) Vehicle speed", loc="left", fontsize=9.0, fontweight="bold", pad=3.5)

    for lbl, auto, man, col, ls in series:
        ax_s.plot([f["E_m"] for f in auto], [f["actual_steering_deg"] for f in auto], color=col, lw=1.75, ls=ls, zorder=4, clip_on=True)
        cmd_e = [f["E_m"] for f in auto if f.get("command_steering_deg") is not None]
        cmd_s = [f["command_steering_deg"] for f in auto if f.get("command_steering_deg") is not None]
        ax_s.plot(cmd_e, cmd_s, color=col, lw=1.0, ls=(0, (3.0, 1.8)), alpha=0.72, zorder=3, clip_on=True)
    ax_s.axhline(0.0, color="#94A3B8", lw=0.7, ls=":", zorder=1)
    ax_s.set_ylim(-198, 175)
    ax_s.set_yticks([-100, 0, 100])
    ax_s.set_ylabel("Steering [deg]", fontsize=8.8, labelpad=0.6)
    ax_s.set_title("(c) Steering response", loc="left", fontsize=9.0, fontweight="bold", pad=3.5)

    top_leg = [
        Line2D([0], [0], color=C_OLD, lw=1.9, ls="--", label=r"Old Flow ($\beta=0$)"),
        Line2D([0], [0], color=C_R20, lw=2.0, ls="-", label=r"RBFlow ($\beta=20$)"),
        Line2D([0], [0], color=C_R18, lw=1.8, ls="-.", label=r"RBFlow ($\beta=18$)"),
        Line2D([0], [0], color="#475569", lw=1.4, ls=":", label="Manual"),
        Line2D([0], [0], color="#475569", lw=1.2, ls=(0, (3.0, 1.8)), label="MPC cmd"),
    ]
    fig.legend(
        handles=top_leg, loc="upper center", bbox_to_anchor=(0.515, 1.015), ncol=5,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", framealpha=0.96,
        fontsize=8.4, columnspacing=0.72, handlelength=1.25, handletextpad=0.25, borderpad=0.14,
    )

    _save(fig, V43_FIG / "real_visual/fig10_real_control_tie.pdf", "fig11_real_control_tie.png", tight=True, pad=0.012)


# =============================================================================
# FIG. 12: Single-Column Jetson Orin Profiling (3.45 x 3.26 in native, >=8.4 pt)
# Zero-collision vertically staggered bar pairs in (b) + opaque white badge in (a)!
# =============================================================================
def build_fig12():
    BLUE, ORANGE, CRIMSON, EMERALD, SLATE = "#005A9C", "#E87722", "#C0392B", "#008B5E", "#5B6C7D"

    fig = plt.figure(figsize=(3.48, 2.90))
    ax1 = fig.add_axes([0.348, 0.692, 0.644, 0.268])
    ax2 = fig.add_axes([0.348, 0.082, 0.644, 0.405])

    labels = [
        "CPU (Shadow, 178)",
        "GPU Eager (n=98)",
        "Graphs (Live+Log)",
        "Graphs (Shadow, 43k)",
        "Old Flow (Mode A)",
    ]
    meds = np.array([2041.9, 930.7, 142.4, 98.8, 43.2])
    p95s = np.array([3126.0, 1040.5, 183.3, 132.4, 66.8])
    colors = [CRIMSON, ORANGE, BLUE, EMERALD, SLATE]
    annots = ["2042 ms (1.0×)", "931 ms (2.2×)", "135–150 ms", "98.8 ms (20.7×)", "40–47 ms"]
    y = np.arange(len(labels)) * 1.15
    ax1.barh(y, meds, height=0.62, color=colors, alpha=0.88, edgecolor="#1F2933", lw=0.6, zorder=3)
    for yi, m, p95 in zip(y, meds, p95s):
        ax1.plot([m, p95], [yi, yi], color="#111111", lw=1.25, zorder=4)
        ax1.plot([p95, p95], [yi - 0.17, yi + 0.17], color="#111111", lw=1.25, zorder=4)
    ax1.axvline(100.0, color=BLUE, ls="--", lw=1.05, alpha=0.85, zorder=2)
    ax1.set_xscale("log")
    ax1.set_xlim(18, 950000)
    ax1.set_ylim(-0.62, 6.25)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax1.tick_params(axis="x", labelsize=8.4, pad=1.2)
    ax1.set_xlabel("Solve time [ms] (log, P95 whisker)", fontsize=8.8, labelpad=1.0)
    ax1.set_title("(a) Jetson Orin Latency & Speedup", fontweight="bold", fontsize=8.8, pad=2.8)
    ax1.grid(axis="x", which="major", ls=":", alpha=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for idx_r, (yi, p95, txt) in enumerate(zip(y, p95s, annots)):
        is_bottom = (idx_r == 4)
        ax1.text(
            p95 * (1.22 if not is_bottom else 1.18), yi, txt,
            va="center", ha="left", fontsize=8.4, color="#0F172A",
            fontweight="bold" if idx_r in (2, 3) else "normal",
            bbox=dict(boxstyle="round,pad=0.11", facecolor="white", edgecolor="none", alpha=0.98) if is_bottom else None,
            zorder=10 if is_bottom else 6,
        )
    ax1.annotate(
        "100 ms (10 Hz MPC)", xy=(100.0, 5.62), xytext=(320.0, 5.66),
        fontsize=8.4, color=BLUE, fontweight="bold", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.09", facecolor="#F0F6FC", edgecolor=BLUE, lw=0.55, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9, shrinkA=1, shrinkB=2), zorder=5,
    )

    modules = [
        "16-Step MMD Opt.\n(ODE+Bwd+Krn)",
        "Host→Dev. Sync\n(Memory Copy)",
        "5-Head Survival\n(H=40 Risk)",
        "Init. Rollout /\nTelemetry",
        "Total Core Solve\n(excl. middleware)",
    ]
    eager_ms = np.array([737.0, 118.0, 52.0, 18.0, 925.0])
    graph_ms = np.array([52.0, 0.75, 2.0, 18.0, 72.0])
    ym = np.arange(len(modules)) * 1.40
    h = 0.36
    off_bar = 0.25
    ax2.barh(ym - off_bar, eager_ms, height=h, color=ORANGE, alpha=0.88, edgecolor="#1F2933", lw=0.55,
             label="Eager (17.9k)", zorder=3)
    ax2.barh(ym + off_bar, graph_ms, height=h, color=EMERALD, alpha=0.90, edgecolor="#1F2933", lw=0.55,
             label="Graphs (0 err.)", zorder=3)
    ax2.set_xscale("log")
    ax2.set_xlim(0.5, 95000)
    ax2.set_ylim(-0.70, 6.32)
    ax2.invert_yaxis()
    ax2.set_yticks(ym)
    ax2.set_yticklabels(modules, fontsize=8.4)
    for t in ax2.get_yticklabels():
        t.set_linespacing(0.80)
    ax2.set_xticks([1e0, 1e1, 1e2, 1e3, 1e4])
    ax2.tick_params(axis="x", labelsize=8.4, pad=1.2)
    ax2.set_xlabel("Module compute time [ms] (log)", fontsize=8.8, labelpad=1.0)
    ax2.set_title("(b) Per-Module Breakdown", fontweight="bold", fontsize=8.8, pad=2.8)
    ax2.grid(axis="x", which="major", ls=":", alpha=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    eager_labels = ["737 ms", "118 ms", "52 ms", "18 ms", "925 ms"]
    graph_labels = ["52 ms (14.2×)", "Static buf.", "2 ms (26×)", "8+10 ms", "72 ms (12.8×)"]
    for yi, em, gm, el, gl in zip(ym, eager_ms, graph_ms, eager_labels, graph_labels):
        ax2.text(em * 1.25, yi - off_bar - 0.08, el, va="center", ha="left", fontsize=8.4, color="#7A3B00", zorder=6)
        ax2.text(gm * 1.28, yi + off_bar + 0.12, gl, va="center", ha="left", fontsize=8.4, color="#005538", fontweight="bold", zorder=6)

    ax2.legend(
        loc="center right", bbox_to_anchor=(0.995, 0.50), ncol=1,
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96,
        borderpad=0.12, handlelength=0.88, handletextpad=0.20, labelspacing=0.12, fontsize=8.4,
    )

    _save(fig, V43_FIG / "real_visual/fig11_real_compute_orin_tie.pdf", "fig12_real_compute_orin_tie.png", tight=True, pad=0.012)


def main():
    build_fig3()
    build_fig4_and_fig5()
    build_fig6()
    build_fig7()
    build_fig8()
    build_fig9()
    build_fig10_and_fig11()
    print("\n[ALL DONE] Generated all active V46 TIE vector figures (native widths, >=8.3 pt, zero legend occlusion)!")


if __name__ == "__main__":
    main()
