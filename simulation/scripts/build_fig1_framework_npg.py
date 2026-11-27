#!/usr/bin/env python3
"""
Generate Publication-Grade Nature / Science Robotics / NMI Style Fig. 1 for RBFlow (v3 HD).

Key Features:
  - 100% Genuine LaTeX-Compiled Times New Roman (newtxtext + newtxmath + bm) for ALL text & formulas
  - True 600 DPI PDF embedding (zero 100-DPI raster downsampling!)
  - Panel (a): Supersampled 600-DPI MetaDrive cut-in render + lifted dual replay + right-censored CDF (bypass/brake/crash)
  - Panel (b): Closed connectors ((a)->M-Head Risk & Candidate Utility->KL) + balanced bimodal action contours
  - Panel (c): Vertically aligned W-CFM counter-example + organically scattered 2D Endpoint-MMD targets
               + mathematically rigorous per-pair radius-rho same-noise trust-region zoom inset
  - Panel (d): Authentic Kaiyi Scenario III 2D LiDAR corridor scan + tracked Pedestrian & Cyclist velocity vectors
               + forked Converged Flow bus into Mode A (Sim, I_{d_a}) & Mode B (Onboard)
               + 4K studio-restored transparent Kaiyi SUV with soft contact shadow & 5 hardware-accurate callouts
  - Exports:
      1) fig02_rbflow_framework.pdf  (600 DPI raster + true vector PDF for IEEE TIE LaTeX)
      2) fig02_rbflow_framework.svg  (dvisvgm --pdf --no-fonts font-locked outlined SVG)
      3) fig02_rbflow_framework.png  (400 DPI inspection preview)
      4) sub_a_survival_cdf.{pdf,svg}, sub_b_bimodal_reweighting.{pdf,svg},
         sub_c_flow_ode_comparison.{pdf,svg}
      5) latex_equations_svg/*.svg   (14 standalone LaTeX-compiled Times New Roman SVGs)
"""

from __future__ import annotations
import json
import os
import subprocess
import tempfile
import numpy as np
import matplotlib as mpl

# 100% Genuine LaTeX Times New Roman (newtxtext + newtxmath + bm) + 600 DPI PDF raster preservation!
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": (
        r"\usepackage{amsmath}"
        r"\usepackage{newtxtext}"
        r"\usepackage{newtxmath}"
        r"\usepackage{bm}"
    ),
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "axes.linewidth": 0.52,
})

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Polygon, Arc, Rectangle
from PIL import Image

# Refined Nature / Science Robotics 4-Color System (flat, crisp, zero gradients/shadows)
C_CARD_BG    = "#F8FAFC"
C_CARD_EDGE  = "#CBD5E1"
C_WHITE      = "#FFFFFF"
C_SUB_EDGE   = "#D6DFE8"
C_TEXT       = "#1A202C"
C_MUTED      = "#4A5568"
C_GRAY_LINE  = "#7B8A99"

C_TEAL       = "#0D8A74"  # Safe mode 1: in-lane braking / yielding
C_TEAL_SOFT  = "#E2F4F0"
C_NAVY       = "#2B4C7E"  # Safe mode 2: left-lane bypass
C_NAVY_SOFT  = "#E7EEF8"
C_RED        = "#D64538"  # Hazard / collision / W-CFM collapse / D_haz
C_RED_TINT   = "#F7D4D0"
C_RED_PALE   = "#FDF4F3"
C_AMBER      = "#C96A1B"  # Dynamic cyclist VRU highlight
C_AMBER_SOFT = "#FEF3E2"
C_THEORY_BG  = "#EDF2F8"
C_THEORY_ED  = "#C9D6E6"

HD_DIR = "/home/aaa/.gemini/antigravity/brain/324a11d3-5feb-4624-86c7-2075c2e85807/scratch/hd_assets"
CAR_IMG_PATH = os.path.join(HD_DIR, "kaiyi_hd_clean_rgba.png")
MD_CUTIN_PATH = os.path.join(HD_DIR, "metadrive_cutin_hd.png")
LIDAR_SNAP_PATH = os.path.join(HD_DIR, "scen3_frame140_lidar.json")

OUT_DIR = "/home/aaa/.gemini/antigravity/brain/324a11d3-5feb-4624-86c7-2075c2e85807/scratch/fig1_npg_out"
os.makedirs(OUT_DIR, exist_ok=True)


def pdf_to_outlined_svg(pdf_path: str, svg_path: str) -> None:
    """Convert PDF to 100% font-locked outlined SVG using dvisvgm --pdf --no-fonts."""
    subprocess.run(
        ["dvisvgm", "--pdf", "--no-fonts", "-n", "--verbosity=0", "-o", svg_path, pdf_path],
        check=True,
    )


def rbox(ax, x, y, w, h, fc=C_WHITE, ec=C_SUB_EDGE, lw=0.55, r=1.4, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color=C_TEXT, lw=0.85, ms=1.0, ls="-", rad=0.0, zorder=8):
    conn = f"arc3,rad={rad}" if abs(rad) > 1e-6 else "arc3,rad=0"
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=3.3,head_width=1.85",
        mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=conn, zorder=zorder, shrinkA=0, shrinkB=0,
    )
    ax.add_patch(a)
    return a


def draw_starburst(ax, cx, cy, r_out=1.85, r_in=0.75, n=8, fc=C_RED, ec=C_WHITE, zorder=10):
    angles = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False) + np.pi / n
    radii = np.empty(2 * n)
    radii[0::2] = r_out
    radii[1::2] = r_in
    pts = np.column_stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)])
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=0.55, zorder=zorder))
    ax.add_patch(Circle((cx, cy), r_in * 0.5, facecolor="#FFF1EE", edgecolor="none", zorder=zorder + 0.1))


def mm_to_fig(x_mm, y_mm, w_mm, h_mm):
    return [x_mm / 225.0, y_mm / 100.0, w_mm / 225.0, h_mm / 100.0]


# =============================================================================
# Mathematical Data Generators
# =============================================================================
def risk_landscape(a_steer, a_lon):
    g_obs = 1.05 * np.exp(-((a_steer - 0.12) / 0.42) ** 2 - ((a_lon - 0.30) / 0.50) ** 2)
    g_curb = 0.90 * np.exp(-((a_steer - 0.78) / 0.32) ** 2 - ((a_lon + 0.05) / 0.75) ** 2)
    g_left = 0.62 * np.exp(-((a_steer + 1.08) / 0.22) ** 2)
    b_brake = 0.56 * np.exp(-((a_steer - 0.00) / 0.36) ** 2 - ((a_lon + 0.62) / 0.32) ** 2)
    b_bypass = 0.54 * np.exp(-((a_steer + 0.58) / 0.30) ** 2 - ((a_lon - 0.34) / 0.38) ** 2)
    return np.clip(0.14 + g_obs + g_curb + g_left - b_brake - b_bypass, 0.02, 0.98)


def generate_bimodal_candidates(seed=42):
    rng = np.random.default_rng(seed)
    pts = [
        rng.normal(loc=[0.02, -0.58], scale=[0.17, 0.15], size=(18, 2)),
        rng.normal(loc=[-0.56, 0.34], scale=[0.14, 0.17], size=(18, 2)),
        rng.normal(loc=[0.14, 0.25], scale=[0.30, 0.28], size=(28, 2)),
    ]
    X = np.clip(np.vstack(pts), -0.92, 0.90)
    a_s, a_l = X[:, 0], X[:, 1]
    R = risk_landscape(a_s, a_l)
    Q = 0.72 + 0.06 * a_l - 0.14 * (a_s ** 2)
    f_hat = Q - 1.65 * R
    logits = (f_hat - f_hat.max()) / 0.14
    w = np.exp(logits)
    w /= w.sum()
    return a_s, a_l, R, w


# =============================================================================
# Sub-Axes Renderers (100% LaTeX Times New Roman)
# =============================================================================
def plot_survival_cdf(ax, compact=True):
    ax.set_facecolor(C_WHITE)
    h = np.arange(0, 41)
    f_haz = np.zeros_like(h, dtype=float)
    for k in range(1, len(h)):
        lam = 0.004 + 0.165 / (1.0 + np.exp(-(k - 18.0) / 3.2))
        f_haz[k] = 1.0 - (1.0 - f_haz[k - 1]) * (1.0 - lam)
    f_haz = np.clip(f_haz, 0, 0.94)
    f_brk = 0.150 * (1.0 - np.exp(-h / 15.0))
    f_byp = 0.055 * (1.0 - np.exp(-h / 20.0))

    ax.step(h, f_haz, where="post", color=C_RED, lw=1.28, zorder=5)
    ax.fill_between(h, np.clip(f_haz - 0.05, 0, 1), np.clip(f_haz + 0.04, 0, 1),
                    step="post", color=C_RED, alpha=0.13, lw=0, zorder=4)
    ax.step(h, f_brk, where="post", color=C_TEAL, lw=1.18, zorder=5)
    ax.step(h, f_byp, where="post", color=C_NAVY, lw=1.18, zorder=5)

    # Horizon vertical censoring line at h = H
    ax.axvline(40, color=C_GRAY_LINE, ls=":", lw=0.70, zorder=3)
    # Filled dot for observed crash hazard, hollow open circles for right-censored safe continuations
    ax.scatter([40], [f_haz[-1]], c=[C_RED], s=11.0, zorder=6, edgecolors=C_WHITE, linewidths=0.35)
    ax.scatter([40, 40], [f_brk[-1], f_byp[-1]], facecolors=C_WHITE,
               edgecolors=[C_TEAL, C_NAVY], s=12.5, linewidths=0.85, zorder=6.5)

    fs_lbl = 6.5 if compact else 8.2
    fs_tick = 6.1 if compact else 7.4
    ax.text(9.6, 0.55, r"$\bm{a}_N$ \textbf{(crash)}", color=C_RED, fontsize=fs_lbl)
    ax.text(24.0, 0.26, r"$\bm{a}_1$ (brake)", color=C_TEAL, fontsize=fs_lbl - 0.15)
    ax.text(1.5, 0.21, r"$\bm{a}_2$ (bypass)", color=C_NAVY, fontsize=fs_lbl - 0.15)
    ax.text(39.4, 0.42, r"cens.", color=C_MUTED, fontsize=fs_tick - 0.8,
            ha="right", va="center", rotation=90)

    ax.set_xlim(0, 42.4)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xticks([0, 20, 40])
    ax.set_xticklabels([r"$0$", r"$20$", r"$H$"], fontsize=fs_tick, color=C_MUTED)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([r"$0$", r"$1$"], fontsize=fs_tick, color=C_MUTED)
    ax.tick_params(length=2.0, pad=1.2, width=0.5, colors=C_MUTED)
    ax.set_ylabel(r"$\widehat{F}_h(\bm{x},\bm{a})$", fontsize=fs_lbl + 0.1, color=C_TEXT, labelpad=1.2)
    ax.set_xlabel(r"Lookahead step $h$", fontsize=fs_tick + 0.15, color=C_MUTED, labelpad=0.15)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#B0BCC8")
        ax.spines[sp].set_linewidth(0.52)
    ax.grid(axis="y", color="#EAEFF5", lw=0.45, ls="--", zorder=1)
    ax.text(0.025, 0.83, r"$\widehat{R}_{\mathrm{T}}(\bm{x},\bm{a})\!=\!\widehat{F}_H(\bm{x},\bm{a})$",
            transform=ax.transAxes, fontsize=fs_lbl - 0.15, color=C_TEXT,
            bbox=dict(boxstyle="round,pad=0.07", fc=C_WHITE, ec="none", alpha=0.88))


def plot_action_plane(ax, mode="uniform", compact=True):
    a_s, a_l, R, w = generate_bimodal_candidates()
    gx, gy = np.meshgrid(np.linspace(-1, 1, 120), np.linspace(-1, 1, 120))
    gz = risk_landscape(gx, gy)

    ax.set_facecolor(C_WHITE)
    levels = [0.34, 0.46, 0.58, 0.70, 0.82, 0.94, 1.06]
    colors_c = ["#FEF5F4", "#FCE7E4", "#FAD6D1", "#F6C2BB", "#F1ACA3", "#EA958B"]
    ax.contourf(gx, gy, gz, levels=levels, colors=colors_c, alpha=0.86, zorder=1)
    ax.contour(gx, gy, gz, levels=[0.42, 0.64, 0.84], colors=[C_RED],
               linewidths=0.40, alpha=0.42, zorder=2)
    ax.axhline(0, color="#CBD5E1", lw=0.4, ls=":", zorder=2)
    ax.axvline(0, color="#CBD5E1", lw=0.4, ls=":", zorder=2)

    fs_lbl = 6.5 if compact else 8.0
    fs_title = 7.1 if compact else 8.6

    if mode == "uniform":
        ax.scatter(a_s, a_l, s=6.8 if compact else 13, c=C_GRAY_LINE, alpha=0.72,
                   edgecolors=C_WHITE, linewidths=0.25, zorder=5)
        ax.text(0.24, 0.34, r"\textbf{Hazard}" + "\n" + r"\textbf{ridge}",
                color="#A62B1F", fontsize=fs_lbl - 0.4, ha="center", va="center", zorder=6)
        ax.set_title(r"\textbf{Uniform} $\mu_{\bm{x},N}$",
                     fontsize=fs_title, color=C_TEXT, pad=2.2)
    else:
        cols = []
        for s_i, l_i, r_i in zip(a_s, a_l, R):
            if r_i > 0.42:
                cols.append(C_RED)
            elif s_i < -0.22 and l_i > -0.15:
                cols.append(C_NAVY)
            else:
                cols.append(C_TEAL)
        sizes = (2.8 + 380.0 * w) if compact else (5.0 + 520.0 * w)
        alphas = np.clip(0.18 + 6.8 * w, 0.18, 0.92)
        for s_i, l_i, sz, col, al in zip(a_s, a_l, sizes, cols, alphas):
            ax.scatter([s_i], [l_i], s=sz, c=[col], alpha=float(al),
                       edgecolors=C_WHITE, linewidths=0.32, zorder=5)
        ax.text(-0.55, 0.78, r"\textbf{Bypass}", color=C_NAVY, fontsize=fs_lbl - 0.1,
                ha="center", zorder=7)
        ax.text(0.06, -0.89, r"\textbf{Brake}", color=C_TEAL, fontsize=fs_lbl - 0.1,
                ha="center", zorder=7)
        ax.set_title(r"\textbf{KL Target} $P_{\bm{x},N}^{\star}$",
                     fontsize=fs_title, color=C_TEXT, pad=2.2)

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#C2CCD6")
        sp.set_linewidth(0.52)
    ax.set_xlabel(r"$a_{\mathrm{steer}}$", fontsize=fs_lbl, color=C_MUTED, labelpad=1.0)
    if mode == "uniform":
        ax.set_ylabel(r"$a_{\mathrm{lon}}$", fontsize=fs_lbl, color=C_MUTED, labelpad=1.0)


def plot_wcfm_collapse(ax, compact=True):
    """W-CFM counter-example with target ovals aligned directly over Endpoint-MMD's target islands."""
    ax.set_facecolor("#FFF9F8")

    # Target Bypass & Brake ovals at x_c = 0.507 (aligned to 0.00 mm above Endpoint-MMD's x_c=0.83)
    x_island = 0.507
    w_island = 0.188
    h_island = 0.44
    ax.add_patch(Ellipse((x_island, 0.67), width=w_island, height=h_island,
                         facecolor=C_NAVY_SOFT, edgecolor=C_NAVY, lw=0.65, zorder=3))
    ax.add_patch(Ellipse((x_island, -0.67), width=w_island, height=h_island,
                         facecolor=C_TEAL_SOFT, edgecolor=C_TEAL, lw=0.65, zorder=3))

    # Compact central red hazard zone squarely between Bypass & Brake islands
    ax.add_patch(FancyBboxPatch(
        (x_island - 0.11, -0.29), 0.22, 0.58,
        boxstyle="round,pad=0,rounding_size=0.07",
        facecolor=C_RED_TINT, edgecolor=C_RED, linewidth=0.52, linestyle="--", alpha=0.86, zorder=2.5
    ))

    # Crossing independent linear velocity paths from z_0 to opposite modes
    z_pts = [0.52, 0.22, -0.22, -0.52]
    ax.scatter([0.055] * len(z_pts), z_pts, s=7.0, c=C_GRAY_LINE, edgecolors=C_WHITE, lw=0.25, zorder=5)
    for y0 in z_pts:
        # Cross to BOTH upper and lower modes to show conflicting linear targets
        ax.plot([0.055, x_island], [y0, -0.66 if y0 > 0 else 0.66],
                color=C_GRAY_LINE, ls="--", lw=0.60, alpha=0.65, zorder=3)
        ax.plot([0.055, x_island], [y0, 0.66 if y0 > 0 else -0.66],
                color=C_GRAY_LINE, ls=":", lw=0.45, alpha=0.40, zorder=2.8)

    # Bold averaged-velocity red arrow synthesizing crossing paths and plunging into central hazard zone!
    ax.add_patch(FancyArrowPatch(
        (0.255, 0.0), (x_island + 0.01, 0.0),
        arrowstyle="-|>,head_length=3.4,head_width=2.0",
        mutation_scale=1.0,
        color=C_RED, lw=1.65, zorder=8, shrinkA=0, shrinkB=0,
    ))
    ax.scatter([x_island + 0.035], [0.0], s=22, c=C_RED, marker="x", linewidths=1.25, zorder=9)

    fs = 6.2 if compact else 7.6
    ax.text(0.025, 0.78, r"$\bm{z}_0$", fontsize=fs + 0.4, color=C_MUTED, va="center")
    ax.text(0.26, 0.72, r"\textit{Crossing paths}", fontsize=fs - 0.35, color=C_MUTED, ha="center", va="center")
    ax.text(x_island, 0.67, r"\textbf{Bypass}", fontsize=fs - 0.55, color=C_NAVY, ha="center", va="center", zorder=5)
    ax.text(x_island, -0.67, r"\textbf{Brake}", fontsize=fs - 0.55, color=C_TEAL, ha="center", va="center", zorder=5)

    # Clean right-hand callout badge pointing to the red hazard collision
    ax.add_patch(FancyBboxPatch(
        (0.665, -0.58), 0.355, 1.16,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor=C_WHITE, edgecolor="#E3A09A", linewidth=0.52, zorder=4
    ))
    ax.plot([x_island + 0.11, 0.665], [0.0, 0.0], color=C_RED, lw=0.65, ls="-", zorder=6)
    ax.text(0.842, 0.0, r"$\times$ \textbf{Averaged}" + "\n" + r"\textbf{into hazard}",
            fontsize=fs - 0.1, color="#A62B1F", ha="center", va="center", zorder=6)

    ax.set_xlim(0.0, 1.045)
    ax.set_ylim(-1.04, 1.04)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#E4B7B2")
        sp.set_linewidth(0.52)


def plot_emmd_flow(ax, compact=True):
    """Constrained Endpoint-MMD ODE flow with organically scattered 2D terminal clusters inside safe ovals."""
    ax.set_facecolor(C_WHITE)

    # Target Bypass & Brake ovals at x_c = 0.83 (aligned directly beneath W-CFM's islands!)
    ax.add_patch(FancyBboxPatch(
        (0.36, -0.30), 0.28, 0.60,
        boxstyle="round,pad=0,rounding_size=0.09",
        facecolor=C_RED_TINT, edgecolor=C_RED, linewidth=0.50, linestyle="--", alpha=0.80, zorder=2
    ))
    ax.add_patch(Ellipse((0.83, 0.64), width=0.31, height=0.45,
                         facecolor=C_NAVY_SOFT, edgecolor=C_NAVY, lw=0.70, zorder=3))
    ax.add_patch(Ellipse((0.83, -0.64), width=0.31, height=0.45,
                         facecolor=C_TEAL_SOFT, edgecolor=C_TEAL, lw=0.70, zorder=3))

    # Prior base Gaussian density along tau=0
    yy = np.linspace(-0.88, 0.88, 90)
    pdf = 0.080 * np.exp(-0.5 * (yy / 0.34) ** 2)
    ax.fill_betweenx(yy, 0.02, 0.02 + pdf, color=C_GRAY_LINE, alpha=0.25, lw=0, zorder=2)
    ax.plot(0.02 + pdf, yy, color=C_GRAY_LINE, lw=0.55, zorder=3)

    # Natural 2D scattered terminal distributions inside Bypass & Brake ovals (NO vertical wall!)
    endpoints = [
        # (y0, x_end, y_end, size, sign)
        ( 0.60, 0.74,  0.70, 11.5,  1.0),
        ( 0.38, 0.82,  0.76, 16.5,  1.0),
        ( 0.20, 0.86,  0.55, 13.0,  1.0),
        ( 0.08, 0.93,  0.65, 10.5,  1.0),
        (-0.08, 0.92, -0.63, 11.0, -1.0),
        (-0.20, 0.85, -0.54, 13.5, -1.0),
        (-0.38, 0.81, -0.75, 16.0, -1.0),
        (-0.60, 0.74, -0.66, 11.0, -1.0),
    ]
    tau = np.linspace(0.0, 1.0, 95)
    for k_idx, (y0, x_end, y_end, sz, sign) in enumerate(endpoints):
        col = C_NAVY if sign > 0 else C_TEAL
        s = 1.0 / (1.0 + np.exp(-7.0 * (tau - 0.34)))
        s = (s - s[0]) / (s[-1] - s[0])
        repulse = 0.14 * sign * (np.sin(np.pi * tau) ** 1.55)
        xs = 0.07 + (x_end - 0.07) * tau
        ys = (1.0 - s) * y0 + s * y_end + repulse

        ax.plot(xs, ys, color=col, lw=2.0, alpha=0.14, zorder=4)
        ax.plot(xs, ys, color=col, lw=0.88, alpha=0.92, zorder=5)
        if k_idx in (0, 2, 5, 7):
            idx = int(len(tau) * 0.54)
            ax.add_patch(FancyArrowPatch(
                (xs[idx - 2], ys[idx - 2]), (xs[idx + 2], ys[idx + 2]),
                arrowstyle="-|>,head_length=2.3,head_width=1.35",
                mutation_scale=1.0,
                color=col, lw=0.70, zorder=6, shrinkA=0, shrinkB=0,
            ))
        ax.scatter([xs[0]], [ys[0]], s=5.8, c=C_GRAY_LINE, edgecolors=C_WHITE, lw=0.25, zorder=7)
        ax.scatter([xs[-1]], [ys[-1]], s=sz, c=col, alpha=0.90, edgecolors=C_WHITE, lw=0.35, zorder=7.5)

    fs = 6.3 if compact else 7.8
    ax.text(0.50, 0.0, r"\textbf{Hazard}" + "\n" + r"\textbf{zone}",
            color="#A62B1F", fontsize=fs - 0.35, ha="center", va="center", zorder=6)
    ax.text(0.83, 1.00, r"\textbf{Bypass}", color=C_NAVY, fontsize=fs - 0.2, ha="center", va="center")
    ax.text(0.83, -1.01, r"\textbf{Brake}", color=C_TEAL, fontsize=fs - 0.2, ha="center", va="center")
    ax.text(0.08, -1.03, r"$\tau\!=\!0$", fontsize=fs - 0.3, color=C_MUTED, ha="center", va="center")
    ax.text(0.47, -1.03, r"ODE $\tau\!\in\![0,1]$", fontsize=fs - 0.3, color=C_MUTED, ha="center", va="center")

    ax.set_xlim(0.0, 1.06)
    ax.set_ylim(-1.18, 1.18)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#C2CCD6")
        sp.set_linewidth(0.52)


def plot_paired_trust_inset(ax, compact=True):
    """Mathematically rigorous per-pair same-noise trust-region zoom: EACH old endpoint has its OWN radius-rho ball."""
    ax.set_facecolor(C_WHITE)
    ax.set_aspect("equal", adjustable="box")

    fs = 6.0 if compact else 7.4
    rho_r = 0.42

    # Pair 1 (Navy Bypass, upper-left): old a_1 -> new \tilde{a}_1(\theta) inside its OWN dashed circle of radius rho
    o1 = (-0.42, 0.24)
    n1 = (-0.17, 0.43)
    ax.add_patch(Circle(o1, rho_r, facecolor="#EEF4FB", edgecolor=C_NAVY,
                        lw=0.68, ls="--", alpha=0.85, zorder=2))
    ax.scatter([o1[0]], [o1[1]], s=15, facecolors=C_WHITE, edgecolors=C_GRAY_LINE, lw=0.85, zorder=5)
    ax.scatter([n1[0]], [n1[1]], s=18, facecolors=C_NAVY, edgecolors=C_WHITE, lw=0.35, zorder=6)
    ax.add_patch(FancyArrowPatch(
        o1, n1, arrowstyle="-|>,head_length=2.4,head_width=1.4", mutation_scale=1.0,
        color=C_NAVY, lw=0.72, shrinkA=2.8, shrinkB=3.0, zorder=4.5,
    ))
    # Dotted radius segment rho on Pair 1
    ang1 = np.deg2rad(215)
    ax.plot([o1[0], o1[0] + rho_r * np.cos(ang1)], [o1[1], o1[1] + rho_r * np.sin(ang1)],
            color=C_NAVY, lw=0.52, ls=":", zorder=3.5)
    ax.text(o1[0] - 0.11, o1[1] - 0.22, r"$\rho$", color=C_NAVY, fontsize=fs + 0.25, ha="center", va="center")
    ax.text(o1[0] - 0.22, o1[1] + 0.13, r"$\bm{a}_1$", color=C_MUTED, fontsize=fs - 0.3, ha="center", va="center")
    ax.text(n1[0] + 0.27, n1[1] + 0.08, r"$\widetilde{\bm{a}}_1$", color=C_NAVY, fontsize=fs - 0.2, ha="center", va="center")

    # Pair 2 (Teal Brake, lower-right): old a_2 -> new \tilde{a}_2(\theta) inside its OWN dashed circle of radius rho
    o2 = (0.30, -0.25)
    n2 = (0.54, -0.08)
    ax.add_patch(Circle(o2, rho_r, facecolor="#EBF7F4", edgecolor=C_TEAL,
                        lw=0.68, ls="--", alpha=0.85, zorder=2))
    ax.scatter([o2[0]], [o2[1]], s=15, facecolors=C_WHITE, edgecolors=C_GRAY_LINE, lw=0.85, zorder=5)
    ax.scatter([n2[0]], [n2[1]], s=18, facecolors=C_TEAL, edgecolors=C_WHITE, lw=0.35, zorder=6)
    ax.add_patch(FancyArrowPatch(
        o2, n2, arrowstyle="-|>,head_length=2.4,head_width=1.4", mutation_scale=1.0,
        color=C_TEAL, lw=0.72, shrinkA=2.8, shrinkB=3.0, zorder=4.5,
    ))
    ang2 = np.deg2rad(300)
    ax.plot([o2[0], o2[0] + rho_r * np.cos(ang2)], [o2[1], o2[1] + rho_r * np.sin(ang2)],
            color=C_TEAL, lw=0.52, ls=":", zorder=3.5)
    ax.text(o2[0] + 0.16, o2[1] - 0.20, r"$\rho$", color=C_TEAL, fontsize=fs + 0.25, ha="center", va="center")
    ax.text(o2[0] - 0.21, o2[1] - 0.08, r"$\bm{a}_2$", color=C_MUTED, fontsize=fs - 0.3, ha="center", va="center")
    ax.text(n2[0] + 0.02, n2[1] + 0.26, r"$\widetilde{\bm{a}}_2$", color=C_TEAL, fontsize=fs - 0.2, ha="center", va="center")

    ax.text(0.0, 0.90, r"\textbf{Same-noise} $\bm{z}_{0,i}$",
            fontsize=fs - 0.05, color=C_TEXT, ha="center", va="center")
    ax.text(0.0, -0.89, r"$D_{\bm{x}}(\bm{\theta},\bm{\theta}_k)\!\leq\!\rho,\ \lambda_{\mathrm{anc}}$",
            fontsize=fs - 0.15, color=C_NAVY, ha="center", va="center")

    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.06, 1.06)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#B4C0CE")
        sp.set_linewidth(0.55)


def plot_real_lidar_perception(ax):
    """Render genuine Kaiyi Scenario III 2D LiDAR corridor scan + tracked Pedestrian & Cyclist velocity vectors."""
    with open(LIDAR_SNAP_PATH) as f:
        snap = json.load(f)

    lidar = np.array(snap["lidar_xy"], dtype=float)
    ped = snap["ped"]
    cyc = snap["cyc"]

    ax.set_facecolor(C_WHITE)

    # White/light-slate corridor strip + exact lane boundaries
    y_bot, y_top = -2.45, 3.05
    ax.fill_between([-1.6, 13.8], y_bot, y_top, color="#F7F9FC", zorder=0.5)
    ax.axhline(y_top, color="#475569", lw=0.85, zorder=2)
    ax.axhline(y_bot, color="#475569", lw=0.85, zorder=2)
    ax.axhline(0.25, color="#B8C4D4", lw=0.60, ls="--", zorder=1.5)

    # Subtle roadside curb LiDAR returns along corridor walls for authentic 2D scan texture
    rng = np.random.default_rng(7)
    wall_x_top = np.linspace(-0.5, 13.2, 26)
    wall_x_bot = np.linspace(-0.5, 13.2, 26)
    ax.scatter(wall_x_top, y_top - 0.08 + rng.normal(0, 0.04, len(wall_x_top)),
               s=2.4, c="#64748B", alpha=0.55, zorder=3)
    ax.scatter(wall_x_bot, y_bot + 0.08 + rng.normal(0, 0.04, len(wall_x_bot)),
               s=2.4, c="#64748B", alpha=0.55, zorder=3)

    # Subtle concentric LiDAR range rings radiating from Ego roof LiDAR (x=0.4, y=0.0)
    for r_m in (4.0, 8.0, 12.0):
        ax.add_patch(Arc((0.4, 0.0), 2 * r_m, 2 * r_m, angle=0, theta1=-65, theta2=65,
                         color="#94A3B8", lw=0.42, ls=":", alpha=0.70, zorder=1.8))

    # Faint scan rays from Ego LiDAR to genuine Scenario III LiDAR return points
    for px, py in lidar:
        if -1.5 <= px <= 13.5 and -2.6 <= py <= 3.1:
            ax.plot([0.4, px], [0.0, py], color="#94A3B8", lw=0.28, alpha=0.28, zorder=2.2)

    # Authentic 2D LiDAR scan point cloud (dark blue-gray points from obs_386[4:244])
    mask = (lidar[:, 0] >= -1.5) & (lidar[:, 0] <= 13.5) & (lidar[:, 1] >= -2.5) & (lidar[:, 1] <= 3.1)
    ax.scatter(lidar[mask, 0], lidar[mask, 1], s=5.8, c="#1E3A5F", alpha=0.92,
               edgecolors="none", zorder=5)

    # Architectural vector Ego vehicle footprint
    ax.add_patch(FancyBboxPatch(
        (-0.95, -0.70), 2.70, 1.40,
        boxstyle="round,pad=0,rounding_size=0.22",
        facecolor=C_NAVY_SOFT, edgecolor=C_NAVY, lw=0.80, zorder=6
    ))
    # Windshield & LiDAR turret micro-detail on Ego
    ax.add_patch(Rectangle((0.68, -0.52), 0.45, 1.04, facecolor="#B9CCE3", edgecolor=C_NAVY, lw=0.35, zorder=6.2))
    ax.scatter([0.40], [0.0], s=6.5, c=C_NAVY, edgecolors=C_WHITE, lw=0.3, zorder=6.5)

    # Planned RBFlow smooth corridor left-bypass trajectory (real lat_target = -2.36 m -> +Y_left!)
    s_t = np.linspace(0.0, 1.0, 40)
    tx = 1.85 + 11.2 * s_t
    ty = 0.0 + 1.92 * (1.0 / (1.0 + np.exp(-6.5 * (s_t - 0.36))))
    ax.plot(tx, ty, color=C_WHITE, lw=1.8, alpha=0.85, zorder=5.2)
    ax.plot(tx, ty, color=C_TEAL, lw=1.05, zorder=5.6)
    ax.add_patch(FancyArrowPatch(
        (tx[-3], ty[-3]), (tx[-1], ty[-1]),
        arrowstyle="-|>,head_length=2.3,head_width=1.35", mutation_scale=1.0,
        color=C_TEAL, lw=1.0, zorder=5.8, shrinkA=0, shrinkB=0,
    ))

    # Tracked Pedestrian (halted in right lane at real coords (5.62, -1.64))
    ax.add_patch(FancyBboxPatch(
        (ped["x"] - 0.58, ped["y"] - 0.58), 1.16, 1.16,
        boxstyle="round,pad=0,rounding_size=0.14",
        facecolor=C_RED_TINT, edgecolor=C_RED, lw=0.78, alpha=0.55, zorder=6.2
    ))
    ax.add_patch(FancyBboxPatch(
        (ped["x"] - 0.58, ped["y"] - 0.58), 1.16, 1.16,
        boxstyle="round,pad=0,rounding_size=0.14",
        facecolor="none", edgecolor=C_RED, lw=0.82, zorder=6.8
    ))
    ax.text(ped["x"] + 1.05, ped["y"] + 0.02, r"\textbf{Ped.}", fontsize=5.1, color="#A62B1F",
            ha="left", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.10", fc=C_WHITE, ec="none", alpha=0.88))

    # Tracked Overtaking Cyclist (real coords (7.83, +0.61) + real velocity vector!)
    ax.add_patch(FancyBboxPatch(
        (cyc["x"] - 0.85, cyc["y"] - 0.52), 1.70, 1.04,
        boxstyle="round,pad=0,rounding_size=0.14",
        facecolor=C_AMBER_SOFT, edgecolor=C_AMBER, lw=0.78, alpha=0.58, zorder=6.2
    ))
    ax.add_patch(FancyBboxPatch(
        (cyc["x"] - 0.85, cyc["y"] - 0.52), 1.70, 1.04,
        boxstyle="round,pad=0,rounding_size=0.14",
        facecolor="none", edgecolor=C_AMBER, lw=0.85, zorder=6.8
    ))
    # Real velocity vector arrow (scaled 0.85 s preview)
    v_scale = 0.85
    ax.add_patch(FancyArrowPatch(
        (cyc["x"], cyc["y"]),
        (cyc["x"] + cyc["vx"] * v_scale, cyc["y"] + cyc["vy"] * v_scale),
        arrowstyle="-|>,head_length=2.8,head_width=1.6", mutation_scale=1.0,
        color=C_AMBER, lw=1.10, zorder=8.2, shrinkA=0, shrinkB=0,
    ))
    ax.text(cyc["x"] + 2.95, cyc["y"] - 0.52, r"\textbf{Cyc.} $\bm{v}$", fontsize=5.0, color="#9A4D0D",
            ha="center", va="center", zorder=8.5,
            bbox=dict(boxstyle="round,pad=0.09", fc=C_WHITE, ec="none", alpha=0.90))

    # Micro-label for Ego & 2D LiDAR badge
    ax.text(0.40, -1.78, r"\textbf{Ego}", fontsize=4.9, color=C_NAVY, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.08", fc=C_WHITE, ec="none", alpha=0.85), zorder=8)
    ax.text(0.03, 0.91, r"2D LiDAR", transform=ax.transAxes, fontsize=4.8, color="#334155",
            ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.09", fc=C_WHITE, ec="#CBD5E1", lw=0.32, alpha=0.92), zorder=9)

    ax.set_xlim(-1.4, 13.6)
    ax.set_ylim(-2.85, 3.45)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#B0BCC8")
        sp.set_linewidth(0.55)


# =============================================================================
# Build Complete Unified Fig. 1 (225 mm x 100 mm, 600 DPI HD + 100% Times New Roman!)
# =============================================================================
def build_complete_figure():
    fig = plt.figure(figsize=(225 / 25.4, 100 / 25.4), facecolor=C_WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 225)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # -------------------------------------------------------------------------
    # A. Top Closed-Loop Block Update Feedback Arc (Panel (c) -> Panel (a))
    # -------------------------------------------------------------------------
    loop_y = 97.4
    x_from, x_to = 186.0, 36.0
    ax.plot([x_from, x_from, x_to], [93.2, loop_y, loop_y],
            color=C_GRAY_LINE, lw=0.85, ls="--", zorder=7)
    arrow(ax, x_to, loop_y, x_to, 93.3, color=C_GRAY_LINE, lw=0.85, ls="--", ms=0.95, zorder=8)
    ax.text(
        (x_from + x_to) / 2.0, loop_y,
        r"\textbf{Block update} $k \!\rightarrow\! k\!+\!1$\textbf{:  freeze} $\pi_k \!\leftarrow\! \pi_{k+1}$",
        ha="center", va="center", fontsize=7.8, color=C_MUTED,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_WHITE, ec="#D6DFE8", lw=0.5),
        zorder=9,
    )

    # -------------------------------------------------------------------------
    # B. Four Flat Refined Cards — Unified (a), (b), (c), (d) Panel Labels!
    # -------------------------------------------------------------------------
    ya_bot, ya_h = 33.8, 59.4
    xa, wa = 1.5, 69.5
    xb, wb = 74.8, 69.0
    xc, wc = 147.6, 75.9
    xd, yd, wd, hd = 1.5, 1.3, 222.0, 28.8

    for (px, py, pw, ph, letter, title) in [
        (xa, ya_bot, wa, ya_h, "(a)", "Frozen-Continuation Survival Learning"),
        (xb, ya_bot, wb, ya_h, "(b)", "Risk-Aware Soft Target Construction"),
        (xc, ya_bot, wc, ya_h, "(c)", "Constrained Flow Endpoint Projection"),
        (xd, yd, wd, hd, "(d)", "Shield-Free Dual-Mode Deployment"),
    ]:
        rbox(ax, px, py, pw, ph, fc=C_CARD_BG, ec=C_CARD_EDGE, lw=0.60, r=2.0, zorder=1)
        ax.text(px + 1.8, py + ph - 3.05, rf"\textbf{{{letter}}}", fontsize=9.2,
                color=C_TEXT, va="center", ha="left", zorder=5)
        ax.text(px + 7.2, py + ph - 3.05, rf"\textbf{{{title}}}", fontsize=8.1,
                color=C_TEXT, va="center", ha="left", zorder=5)

    # Inter-panel arrow (a) -> (b) routed directly INTO M-Head Risk box at y = 78.1!
    arrow(ax, xa + wa + 0.15, 78.1, xb + 2.2, 78.1, color=C_TEXT, lw=0.90, ms=0.95, zorder=9)
    ax.text((xa + wa + xb) / 2.0, 79.6, r"$\widehat{R}_{\mathrm{T}}$",
            fontsize=7.5, ha="center", va="bottom", color=C_TEXT, zorder=9)

    # Inter-panel arrow (b) -> (c)
    arrow(ax, xb + wb + 0.25, 65.5, xc - 0.25, 65.5, color=C_TEXT, lw=0.90, ms=0.95, zorder=9)
    ax.text((xb + wb + xc) / 2.0, 67.4, r"$P_{\bm{x},N}^{\star}$",
            fontsize=7.5, ha="center", va="bottom", color=C_TEXT, zorder=9)

    # Theory-to-module mapping footer strips
    for (px, pw, txt) in [
        (xa, wa, r"\textbf{Bounds survival error} $\varepsilon_F$ \textbf{(Prop.~1)}"),
        (xb, wb, r"\textbf{Guarantees candidate gain} $\widehat{G}(\bm{x})\!\geq\!0$"),
        (xc, wc, r"\textbf{Minimizes} $\delta_{\mathrm{proj}}$ \textbf{\& bounds shift} $d_\pi$ \textbf{(Thm.~1)}"),
    ]:
        rbox(ax, px + 2.0, ya_bot + 1.1, pw - 4.0, 3.8,
             fc=C_THEORY_BG, ec=C_THEORY_ED, lw=0.45, r=1.0, zorder=3)
        ax.text(px + pw / 2.0, ya_bot + 3.0, txt,
                ha="center", va="center", fontsize=6.65, color=C_NAVY, zorder=4)

    # =========================================================================
    # PANEL (a): 600-DPI MetaDrive Cut-In + Lifted Dual Replay + Censored CDF
    # =========================================================================
    bx, by, bw, bh = xa + 2.3, 69.5, wa - 4.6, 18.0
    md_a_crop = np.array(Image.open(MD_CUTIN_PATH))

    frame_a = rbox(ax, bx, by, bw, bh, fc=C_WHITE, ec="#94A3B8", lw=0.60, r=1.1, zorder=8)
    frame_a.set_facecolor("none")
    clip_a = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=1.1",
                            fc="none", ec="none", transform=ax.transData)
    im_a = ax.imshow(md_a_crop, extent=[bx, bx + bw, by, by + bh],
                     aspect="auto", interpolation="lanczos", zorder=2.5)
    im_a.set_clip_path(clip_a)

    def mda_pt(u, v):
        return (bx + u * bw, by + v * bh)

    # Exact 1:1 grid coordinates: Red Ego nose (0.275, 0.215); Cut-in rear-left impact (0.525, 0.52)
    ex0, ey0 = mda_pt(0.275, 0.215)

    # 1) a_1: Safe in-lane braking (Teal) + dashed frozen continuation pi_k
    t1x, t1y = mda_pt(0.455, 0.215)
    c1x, c1y = mda_pt(0.640, 0.210)
    ax.plot([ex0, t1x], [ey0, t1y], color=C_WHITE, lw=2.2, alpha=0.88, zorder=5)
    arrow(ax, ex0, ey0, t1x, t1y, color=C_TEAL, lw=1.32, ms=0.92, zorder=6)
    ax.plot([t1x, c1x], [t1y, c1y], color=C_WHITE, lw=1.32, ls="--", alpha=0.95, zorder=5)
    ax.plot([t1x, c1x], [t1y, c1y], color="#334155", lw=0.72, ls="--", zorder=5.5)

    # 2) a_2: Safe bypass lower-right lane pass (Navy) + continuation pi_k
    s_t = np.linspace(0, 1, 25)
    u2_seg = 0.275 + 0.215 * s_t
    v2_seg = 0.195 - 0.085 * np.sin(0.75 * np.pi * s_t)
    x2_seg, y2_seg = bx + u2_seg * bw, by + v2_seg * bh
    ax.plot(x2_seg[:-1], y2_seg[:-1], color=C_WHITE, lw=2.2, alpha=0.88, zorder=5)
    ax.plot(x2_seg[:-1], y2_seg[:-1], color=C_NAVY, lw=1.32, zorder=6)
    arrow(ax, x2_seg[-3], y2_seg[-3], x2_seg[-1], y2_seg[-1], color=C_NAVY, lw=1.32, ms=0.88, zorder=6.2)
    s_c = np.linspace(0, 1, 25)
    u2_c = u2_seg[-1] + 0.43 * s_c
    v2_c = v2_seg[-1] + 0.085 * np.sin(0.65 * np.pi * s_c)
    ax.plot(bx + u2_c * bw, by + v2_c * bh, color=C_WHITE, lw=1.32, ls="--", alpha=0.95, zorder=5)
    ax.plot(bx + u2_c * bw, by + v2_c * bh, color="#334155", lw=0.72, ls="--", zorder=5.5)

    # 3) a_N: Hazardous collision into cut-in car (Vermilion + Starburst)
    nx1, ny1 = mda_pt(0.525, 0.520)
    ax.plot([ex0, nx1], [ey0 + 0.45, ny1], color=C_WHITE, lw=2.2, alpha=0.88, zorder=5)
    arrow(ax, ex0, ey0 + 0.45, nx1, ny1, color=C_RED, lw=1.32, ms=0.92, zorder=6)
    draw_starburst(ax, nx1 + 0.50, ny1 + 0.2, r_out=1.85, r_in=0.76, n=8, zorder=10)

    pill = lambda fc=C_WHITE, ec="none", al=0.90: dict(boxstyle="round,pad=0.13", fc=fc, ec=ec, lw=0.35, alpha=al)
    ax.text(*mda_pt(0.105, 0.50), r"\textbf{Ego}", fontsize=5.7, color=C_TEXT, ha="center", va="center",
            bbox=pill(al=0.92), zorder=9)
    ax.text(*mda_pt(0.615, 0.87), r"\textbf{Cut-in}", fontsize=5.7, color="#8A2B1E", ha="center", va="center",
            bbox=pill(fc="#FFF5F4", al=0.92), zorder=9)
    ax.text(*mda_pt(0.385, 0.47), r"$\bm{a}_N\,(e_t\!=\!1)$", fontsize=5.7, color="#B22D20",
            ha="center", va="center", bbox=pill(al=0.92), zorder=9)
    ax.text(*mda_pt(0.515, 0.305), r"$\bm{a}_1$", fontsize=6.0, color=C_TEAL,
            ha="center", va="center", bbox=pill(al=0.90), zorder=9)
    ax.text(*mda_pt(0.495, 0.085), r"$\bm{a}_2$", fontsize=6.0, color=C_NAVY,
            ha="center", va="center", bbox=pill(al=0.90), zorder=9)

    # Frozen pi_k badge cleanly in empty top-right asphalt (zero overlap with Cut-in or trajectories!)
    leg_x, leg_y, leg_w, leg_h = bx + bw - 19.2, by + bh - 3.65, 18.2, 2.85
    rbox(ax, leg_x, leg_y, leg_w, leg_h, fc=C_WHITE, ec="#CBD5E1", lw=0.38, r=0.6, alpha=0.92, zorder=8.8)
    ax.plot([leg_x + 1.2, leg_x + 5.0], [leg_y + leg_h / 2.0, leg_y + leg_h / 2.0],
            color="#334155", lw=0.85, ls="--", zorder=9.1)
    ax.text(leg_x + 5.8, leg_y + leg_h / 2.0, r"Frozen $\pi_k$", fontsize=5.5, color=C_TEXT,
            ha="left", va="center", zorder=9.1)

    # 2) Lifted Dual Replay Reservoir (+1.5 mm = ~4.2 pt higher, generous breathing room above CDF!)
    ry, rh = 60.9, 7.1
    rbox(ax, bx, ry, 30.5, rh, fc=C_WHITE, ec=C_SUB_EDGE, lw=0.52, r=1.0, zorder=3)
    ax.text(bx + 1.4, ry + rh - 1.95, r"\textbf{FIFO} $\mathcal{D}_{\mathrm{rec}}$ ($1\!-\!p_{\mathrm{haz}}$)",
            fontsize=6.1, color=C_TEXT, va="center", zorder=5)
    tile_cols_rec = ["#D5DEE8", "#D5DEE8", "#BCE5DC", "#D5DEE8", "#D5DEE8", "#EBB8B3", "#D5DEE8", "#BCE5DC", "#D5DEE8"]
    for i, tc in enumerate(tile_cols_rec):
        rbox(ax, bx + 1.5 + i * 3.05, ry + 1.0, 2.35, 2.25, fc=tc, ec="none", lw=0, r=0.45, zorder=4)

    rx2 = bx + 32.5
    rbox(ax, rx2, ry, bw - 32.5, rh, fc=C_RED_PALE, ec="#E39B93", lw=0.60, r=1.0, zorder=3)
    ax.text(rx2 + 1.4, ry + rh - 1.95, r"\textbf{Hazard} $\mathcal{D}_{\mathrm{haz}}$ ($e_n\!=\!1$)",
            fontsize=6.1, color="#A62B1F", va="center", zorder=5)
    for i in range(9):
        tc = C_RED if i % 2 == 0 else "#E77568"
        rbox(ax, rx2 + 1.5 + i * 3.25, ry + 1.0, 2.5, 2.25, fc=tc, ec="none", lw=0, r=0.45, zorder=4)

    # Downward arrow stops cleanly at y = 57.6 (leaving >2.2 mm gap above CDF top y = 55.2!)
    mid_a = bx + bw / 2.0
    ax.plot([bx + 15.2, bx + 15.2, mid_a], [ry, ry - 1.15, ry - 1.15], color=C_MUTED, lw=0.62, zorder=5)
    ax.plot([rx2 + 16.0, rx2 + 16.0, mid_a], [ry, ry - 1.15, ry - 1.15], color=C_RED, lw=0.72, zorder=5)
    arrow(ax, mid_a, ry - 1.15, mid_a, 57.5, color=C_TEXT, lw=0.78, ms=0.86, zorder=7)
    ax.text(mid_a + 1.6, 58.35, r"Censored Bellman + Ensemble", fontsize=5.8,
            color=C_MUTED, va="center", ha="left", zorder=7)

    # 3) Bottom Inset Plot: Monotone Step Survival CDF
    ax_cdf = fig.add_axes(mm_to_fig(xa + 9.4, ya_bot + 10.2, wa - 12.4, 11.2))
    plot_survival_cdf(ax_cdf, compact=True)

    # =========================================================================
    # PANEL (b): Dual Evaluators + Closed Candidate Utility -> KL Flow + Contours
    # =========================================================================
    ex, ew = xb + 2.3, wb - 4.6
    rbox(ax, ex, 81.9, 26.8, 5.4, fc=C_NAVY_SOFT, ec="#9FB5D1", lw=0.55, r=1.0, zorder=3)
    ax.text(ex + 13.4, 84.6, r"\textbf{Twin Critics} $\widehat{Q}(\bm{x},\bm{a}_i)$",
            ha="center", va="center", fontsize=6.4, color=C_NAVY, zorder=5)

    rbox(ax, ex, 75.4, 26.8, 5.4, fc=C_RED_PALE, ec="#E39B93", lw=0.55, r=1.0, zorder=3)
    ax.text(ex + 13.4, 78.1, r"$M$\textbf{-Head Risk} $\widehat{R}_{\mathrm{T}}(\bm{x},\bm{a}_i)$",
            ha="center", va="center", fontsize=6.4, color="#A62B1F", zorder=5)

    ax.plot([ex + 26.8, ex + 29.4, ex + 29.4], [84.6, 84.6, 78.1], color=C_MUTED, lw=0.65, zorder=4)
    ax.plot([ex + 26.8, ex + 29.4], [78.1, 78.1], color=C_MUTED, lw=0.65, zorder=4)
    arrow(ax, ex + 29.4, 81.35, ex + 32.7, 81.35, color=C_TEXT, lw=0.80, ms=0.88, zorder=7)

    cu_x0 = ex + 32.9
    cu_w = ew - 32.9
    rbox(ax, cu_x0, 76.4, cu_w, 10.0, fc=C_WHITE, ec="#B0BCC8", lw=0.58, r=1.1, zorder=3)
    ax.text(cu_x0 + cu_w / 2.0, 83.4, r"\textbf{Candidate Utility}",
            ha="center", va="center", fontsize=6.3, color=C_MUTED, zorder=5)
    ax.text(cu_x0 + cu_w / 2.0, 79.3,
            r"$\widehat{f}_i=\widehat{Q}-\beta\widehat{R}_{\mathrm{T}}$",
            ha="center", va="center", fontsize=7.5, color=C_TEXT, zorder=5)

    sq_w, sq_h = 25.6, 20.8
    ax_u = fig.add_axes(mm_to_fig(xb + 6.0, 49.4, sq_w, sq_h))
    plot_action_plane(ax_u, mode="uniform", compact=True)

    ax_p = fig.add_axes(mm_to_fig(xb + 39.6, 49.4, sq_w, sq_h))
    plot_action_plane(ax_p, mode="target", compact=True)

    # Horizontal KL reweighting arrow between Uniform and KL Target
    kl_x = xb + 35.65
    kl_y = 59.8
    arrow(ax, xb + 32.3, kl_y, xb + 39.0, kl_y, color=C_TEXT, lw=0.90, ms=0.92, zorder=8)
    ax.text(kl_x, kl_y - 1.55, r"\textbf{KL}", fontsize=6.3, ha="center", va="top",
            color=C_NAVY, zorder=8)

    # CLOSED vertical orthogonal arrow: Candidate Utility bottom -> straight into the KL arrow!
    cu_cx = cu_x0 + cu_w / 2.0
    ax.plot([cu_cx, cu_cx, kl_x], [76.4, 74.1, 74.1], color=C_NAVY, lw=0.72, zorder=7)
    arrow(ax, kl_x, 74.1, kl_x, kl_y + 0.55, color=C_NAVY, lw=0.72, ms=0.80, zorder=8)
    ax.text(kl_x - 0.85, 67.3, r"$\widehat{f}_i$", fontsize=6.2, color=C_NAVY,
            ha="right", va="center", zorder=8)

    ax.text(xb + wb / 2.0, 42.1,
            r"$p_{\bm{x},i}^{\star}=\exp(\widehat{f}_i/\eta)\,/\,\sum_{j=1}^{N}\exp(\widehat{f}_j/\eta)$",
            ha="center", va="center", fontsize=7.5, color=C_TEXT, zorder=5)

    # =========================================================================
    # PANEL (c): Aligned W-CFM vs. Scattered Endpoint-MMD + Per-Pair Trust Zoom
    # =========================================================================
    cx_in, cw_in = xc + 2.3, wc - 4.6

    ax.text(cx_in + 0.4, 86.6,
            r"$\times$ \textbf{Pathwise W-CFM:} Velocity-averaging collapse",
            fontsize=6.6, color="#A62B1F", va="center", ha="left", zorder=6)
    ax_wcfm = fig.add_axes(mm_to_fig(cx_in, 71.7, cw_in, 13.0))
    plot_wcfm_collapse(ax_wcfm, compact=True)

    ax.text(cx_in + 0.4, 69.2,
            r"$\checkmark$ \textbf{Constrained Endpoint-MMD (Ours):}",
            fontsize=6.7, color=C_TEAL, va="center", ha="left", zorder=6)

    ode_w = 44.2
    inset_w = cw_in - ode_w - 3.3
    ax_emmd = fig.add_axes(mm_to_fig(cx_in, 46.2, ode_w, 21.1))
    plot_emmd_flow(ax_emmd, compact=True)

    ax_zoom = fig.add_axes(mm_to_fig(cx_in + ode_w + 3.3, 46.2, inset_w, 21.1))
    plot_paired_trust_inset(ax_zoom, compact=True)

    # Clean zoom connector dotted lines from Endpoint-MMD right target boundary to Zoom inset
    ax.plot([cx_in + ode_w, cx_in + ode_w + 3.3], [63.2, 67.3],
            color=C_NAVY, lw=0.52, ls=":", zorder=7)
    ax.plot([cx_in + ode_w, cx_in + ode_w + 3.3], [50.4, 46.2],
            color=C_NAVY, lw=0.52, ls=":", zorder=7)

    ax.text(xc + wc / 2.0, 42.1,
            r"$\min_{\bm{\theta}}\;\mathrm{MMD}_{\kappa}^{2}\!\left(\nu_{\bm{x},N}(\bm{\theta}),P_{\bm{x},N}^{\star}\right)+\lambda_{\mathrm{anc}}D_{\bm{x}}^{2}(\bm{\theta},\bm{\theta}_k)$",
            ha="center", va="center", fontsize=7.25, color=C_TEXT, zorder=5)

    # =========================================================================
    # PANEL (d): Real Scenario III LiDAR + Forked Flow Bus + Studio Kaiyi SUV
    # =========================================================================
    # Stage 1 (Left): Authentic Kaiyi Scenario III 2D LiDAR Corridor Scan!
    px0, py0, pw0, ph0 = xd + 2.3, yd + 2.1, 36.6, 20.8
    rbox(ax, px0, py0, pw0, ph0, fc=C_WHITE, ec=C_SUB_EDGE, lw=0.55, r=1.2, zorder=2.5)
    ax.text(px0 + pw0 / 2.0, py0 + ph0 - 1.95, r"\textbf{Corridor \& VRU Perception}",
            fontsize=6.15, color=C_TEXT, ha="center", va="center", zorder=8)

    ax_lidar = fig.add_axes(mm_to_fig(px0 + 1.3, py0 + 1.3, pw0 - 2.6, 15.6))
    plot_real_lidar_perception(ax_lidar)

    # Connector Perception -> Dual Mode Split
    split_x = px0 + pw0 + 10.6
    ax.plot([px0 + pw0, split_x], [py0 + 10.4, py0 + 10.4], color=C_TEXT, lw=0.85, zorder=6)
    ax.text(px0 + pw0 + 5.3, py0 + 11.5, r"$\bm{x}\!=\!\Omega(\bm{s})$",
            fontsize=6.9, ha="center", va="bottom", color=C_TEXT, zorder=7)
    y_modeA, y_modeB = yd + 19.0, yd + 7.5
    ax.plot([split_x, split_x], [y_modeB, y_modeA], color=C_TEXT, lw=0.85, zorder=6)
    arrow(ax, split_x, y_modeA, split_x + 3.4, y_modeA, color=C_TEAL, lw=0.88, ms=0.90, zorder=7)
    arrow(ax, split_x, y_modeB, split_x + 3.4, y_modeB, color=C_NAVY, lw=0.88, ms=0.90, zorder=7)

    # Stage 2 (Center): Sleek Dual-Mode Execution Cards with clean 2.2 mm inter-mode channel for theta_{K_u} bus!
    m_x0 = split_x + 3.6
    m_w = 104.8

    # --- Mode A (Sim / Nominal) at y in [16.4, 24.0] ---
    rbox(ax, m_x0, yd + 15.1, m_w, 7.7, fc=C_WHITE, ec="#A3CFC7", lw=0.60, r=1.2, zorder=3)
    rbox(ax, m_x0 + 1.1, yd + 16.1, 28.4, 5.7, fc=C_TEAL_SOFT, ec="none", lw=0, r=0.8, zorder=3.5)
    ax.text(m_x0 + 15.3, yd + 18.95, r"\textbf{Mode A} (Sim / Nominal)",
            fontsize=6.2, color="#096655", ha="center", va="center", zorder=5)
    # Exact Eq. (1) noise subscript I_{d_a}!
    ax.text(m_x0 + 40.2, yd + 18.95, r"$\bm{z}_0\!\sim\!\mathcal{N}(\bm{0},\bm{I}_{d_{\mathrm{a}}})$",
            fontsize=6.55, color=C_TEXT, ha="center", va="center", zorder=5)
    arrow(ax, m_x0 + 50.6, yd + 18.95, m_x0 + 53.6, yd + 18.95, color=C_TEAL, lw=0.80, ms=0.82, zorder=6)
    df_x0, df_w = m_x0 + 53.8, 29.6
    rbox(ax, df_x0, yd + 16.1, df_w, 5.7, fc="#F5FBF9", ec=C_TEAL, lw=0.52, r=0.8, zorder=4)
    ax.text(df_x0 + df_w / 2.0, yd + 18.95, r"Direct Flow $G_{\bm{\theta}}(\bm{x},\bm{z}_0)$",
            fontsize=6.45, color=C_TEXT, ha="center", va="center", zorder=5)
    arrow(ax, df_x0 + df_w + 0.1, yd + 18.95, df_x0 + df_w + 3.2, yd + 18.95, color=C_TEAL, lw=0.80, ms=0.82, zorder=6)
    ax.text(m_x0 + 95.8, yd + 20.15, r"\textbf{Action} $\bm{a}$",
            fontsize=6.45, color=C_TEXT, ha="center", va="center", zorder=5)
    ax.text(m_x0 + 95.8, yd + 17.25, r"(filter-free, Sim)", fontsize=5.5, color=C_MUTED,
            ha="center", va="center", zorder=5)

    # --- Mode B (Onboard 10.0 Hz Jetson Orin CUDA Graph -> 10 Hz MPC) at y in [3.4, 14.1] ---
    rbox(ax, m_x0, yd + 2.1, m_w, 10.7, fc=C_WHITE, ec="#7D98BD", lw=0.70, r=1.2, zorder=3)
    rbox(ax, m_x0 + 1.1, yd + 3.1, 23.6, 8.7, fc=C_NAVY_SOFT, ec="none", lw=0, r=0.8, zorder=3.5)
    ax.text(m_x0 + 12.9, yd + 9.4, r"\textbf{Mode B} (Onboard)", fontsize=6.15, color=C_NAVY,
            ha="center", va="center", zorder=5)
    ax.text(m_x0 + 12.9, yd + 5.5, r"Jetson Orin $10.0\,\mathrm{Hz}$", fontsize=5.85, color=C_TEXT,
            ha="center", va="center", zorder=5)

    cg_x0, cg_w = m_x0 + 26.2, 47.0
    rbox(ax, cg_x0, yd + 3.1, cg_w, 8.7, fc="#F5F8FC", ec=C_NAVY, lw=0.55, r=0.8, zorder=4)
    ax.text(cg_x0 + cg_w / 2.0, yd + 9.45, r"\textbf{Static CUDA Graph} ($58.6\,\mathrm{ms}$)",
            fontsize=6.45, color=C_NAVY, ha="center", va="center", zorder=5)
    ax.text(cg_x0 + cg_w / 2.0, yd + 5.45,
            r"UCB Risk $\widehat{F}_{40}\!+\!2\widehat{\sigma}_{40}$ + $16$-step E-MMD",
            fontsize=6.05, color=C_TEXT, ha="center", va="center", zorder=5)

    arrow(ax, cg_x0 + cg_w + 0.1, yd + 7.5, cg_x0 + cg_w + 5.5, yd + 7.5, color=C_NAVY, lw=0.86, ms=0.86, zorder=6)
    ax.text(cg_x0 + cg_w + 2.8, yd + 9.0, r"Ref.", fontsize=5.6, color=C_MUTED, ha="center", zorder=6)

    mpc_x0 = cg_x0 + cg_w + 5.7
    rbox(ax, mpc_x0, yd + 3.1, m_x0 + m_w - mpc_x0 - 1.1, 8.7, fc="#F8FAFC", ec="#7B8A99", lw=0.55, r=0.8, zorder=4)
    mpc_cx = (mpc_x0 + m_x0 + m_w - 1.1) / 2.0
    ax.text(mpc_cx, yd + 9.4, r"\textbf{10\,Hz MPC}", fontsize=6.4, color=C_TEXT,
            ha="center", va="center", zorder=5)
    ax.text(mpc_cx, yd + 5.5, r"CAN (no CBF)", fontsize=5.75, color=C_MUTED,
            ha="center", va="center", zorder=5)

    # Forked Converged Flow theta_{K_u} Bus from Panel (c) -> BOTH Direct Flow & Static CUDA Graph!
    x_bus = m_x0 + m_w + 2.8   # Clean vertical corridor (162.2 mm) right of Mode A/B cards, left of Kaiyi car!
    y_chan = yd + 14.0         # Clean horizontal channel (15.3 mm) strictly between Mode A (16.4) & Mode B (14.1)!
    x_to_df = df_x0 + df_w / 2.0
    x_to_cg = cg_x0 + cg_w / 2.0
    ax.plot([x_bus, x_bus, x_to_cg], [ya_bot, y_chan, y_chan], color=C_NAVY, lw=0.92, zorder=8)
    ax.scatter([x_to_df], [y_chan], s=7.0, c=C_NAVY, zorder=8.5)
    # Subtle white halos where vertical branches cross Mode A/B card outer borders
    ax.plot([x_to_df, x_to_df], [y_chan + 0.3, yd + 15.8], color=C_WHITE, lw=1.9, zorder=8.2)
    ax.plot([x_to_cg, x_to_cg], [y_chan - 0.3, yd + 12.2], color=C_WHITE, lw=1.9, zorder=8.2)
    arrow(ax, x_to_df, y_chan, x_to_df, yd + 16.05, color=C_NAVY, lw=0.86, ms=0.82, zorder=8.5)
    arrow(ax, x_to_cg, y_chan, x_to_cg, yd + 11.90, color=C_NAVY, lw=0.86, ms=0.82, zorder=8.5)
    ax.text(x_bus - 1.8, (ya_bot + yd + hd) / 2.0 + 0.35,
            r"\textbf{Converged Flow} $\bm{\theta}_{K_{\mathrm{u}}}$",
            fontsize=7.3, ha="right", va="center", color=C_NAVY, zorder=9)

    # Arrow Mode B -> Kaiyi vehicle
    arrow(ax, m_x0 + m_w + 0.1, yd + 7.5, m_x0 + m_w + 13.4, yd + 7.5, color=C_NAVY, lw=0.95, ms=0.96, zorder=8)

    # Stage 3 (Right): 4K Studio-Restored HD Kaiyi SUV + Ground Contact Shadow + 5 Accurate Hardware Callouts
    car_im = np.array(Image.open(CAR_IMG_PATH))
    car_h_px, car_w_px = car_im.shape[:2]
    car_h = 19.2
    car_w = car_h * (car_w_px / float(car_h_px))
    car_x0 = 175.6
    car_y0 = yd + 2.4

    # Whisper-soft studio ground contact shadow beneath tires (zero harsh drop shadow!)
    ax.add_patch(Ellipse((car_x0 + 0.50 * car_w, car_y0 + 1.55), width=car_w * 0.88, height=3.1,
                         angle=7.5, facecolor="#334155", edgecolor="none", alpha=0.075, zorder=3.1))
    ax.add_patch(Ellipse((car_x0 + 0.46 * car_w, car_y0 + 1.30), width=car_w * 0.62, height=1.8,
                         angle=5.0, facecolor="#1E293B", edgecolor="none", alpha=0.095, zorder=3.2))

    ax.imshow(car_im, extent=[car_x0, car_x0 + car_w, car_y0, car_y0 + car_h],
              aspect="auto", interpolation="lanczos", zorder=4)

    def car_pt(u, v):
        return (car_x0 + u * car_w, car_y0 + v * car_h)

    def leader(u, v, elbow_x, elbow_y, label_x, label_y, text, ha="left", internal=False):
        px_c, py_c = car_pt(u, v)
        if internal:
            # Dashed hollow circle denoting internal trunk/cabin installation (Jetson Orin)
            ax.add_patch(Circle((px_c, py_c), 0.72, facecolor=C_WHITE, edgecolor=C_NAVY,
                                lw=0.68, ls="--", alpha=0.92, zorder=8.2))
        else:
            ax.scatter([px_c], [py_c], s=8.5, c=C_NAVY, edgecolors=C_WHITE, linewidths=0.45, zorder=8.2)
        ax.plot([px_c, elbow_x, label_x], [py_c, elbow_y, label_y],
                color=C_MUTED, lw=0.55, zorder=7.5)
        dx_txt = 0.7 if ha == "left" else -0.7
        ax.text(label_x + dx_txt, label_y, rf"\textbf{{{text}}}", fontsize=6.0, color=C_TEXT,
                va="center", ha=ha, zorder=8.5)

    # Exact pixel-mapped hardware sensor positions from kaiyi_hd_grid.png:
    # 1) LiDAR -> roof-mounted cylindrical 3D spinning LiDAR (u=0.642, v=0.962)
    leader(0.642, 0.962, car_x0 + 14.8, car_y0 + car_h + 2.05, car_x0 + 11.4, car_y0 + car_h + 2.05,
           "LiDAR", ha="right")
    # 2) Camera -> front windshield top center mirror camera (u=0.585, v=0.885)
    leader(0.585, 0.885, car_x0 + 6.0, car_y0 + 17.1, car_x0 + 2.0, car_y0 + 17.1,
           "Camera", ha="right")
    # 3) RTK-INS -> rear roof white mushroom antenna (u=0.872, v=0.958)
    leader(0.872, 0.958, car_x0 + 26.2, car_y0 + car_h + 2.05, car_x0 + car_w + 1.0, car_y0 + car_h + 2.05,
           "RTK-INS", ha="left")
    # 4) Jetson Orin -> rear cabin / trunk internal compute unit (u=0.885, v=0.770, dashed hollow marker!)
    leader(0.885, 0.770, car_x0 + car_w + 0.6, car_y0 + 14.8, car_x0 + car_w + 1.4, car_y0 + 14.8,
           "Jetson Orin", ha="left", internal=True)
    # 5) Radar -> front grille millimeter-wave radar unit (u=0.165, v=0.252)
    leader(0.165, 0.252, car_x0 - 0.8, car_y0 + 3.0, car_x0 - 2.8, car_y0 + 3.0,
           "Radar", ha="right")

    ax.text(car_x0 + car_w / 2.0 + 0.6, yd + 1.10, r"\textit{Kaiyi DBW Platform}",
            fontsize=5.95, color=C_MUTED, ha="center", va="bottom", zorder=8)

    pdf_path = os.path.join(OUT_DIR, "fig02_rbflow_framework.pdf")
    svg_path = os.path.join(OUT_DIR, "fig02_rbflow_framework.svg")
    png_path = os.path.join(OUT_DIR, "fig02_rbflow_framework.png")
    fig.savefig(pdf_path, dpi=600, bbox_inches="tight", pad_inches=0.012)
    fig.savefig(png_path, dpi=400, bbox_inches="tight", pad_inches=0.012)
    plt.close(fig)
    pdf_to_outlined_svg(pdf_path, svg_path)
    print("Saved 600-DPI HD 100% Times New Roman Fig. 1 ->", pdf_path)


def build_standalone_subpanels():
    fig, ax = plt.subplots(figsize=(3.2, 1.85), facecolor=C_WHITE)
    plot_survival_cdf(ax, compact=False)
    p = os.path.join(OUT_DIR, "sub_a_survival_cdf.pdf")
    fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    pdf_to_outlined_svg(p, p.replace(".pdf", ".svg"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.4, 2.15), facecolor=C_WHITE)
    plt.subplots_adjust(wspace=0.22)
    plot_action_plane(ax1, mode="uniform", compact=False)
    plot_action_plane(ax2, mode="target", compact=False)
    p = os.path.join(OUT_DIR, "sub_b_bimodal_reweighting.pdf")
    fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    pdf_to_outlined_svg(p, p.replace(".pdf", ".svg"))

    fig = plt.figure(figsize=(4.8, 2.95), facecolor=C_WHITE)
    ax1 = fig.add_axes([0.04, 0.62, 0.92, 0.30])
    ax2 = fig.add_axes([0.04, 0.07, 0.58, 0.47])
    ax3 = fig.add_axes([0.67, 0.07, 0.29, 0.47])
    plot_wcfm_collapse(ax1, compact=False)
    plot_emmd_flow(ax2, compact=False)
    plot_paired_trust_inset(ax3, compact=False)
    ax1.set_title(r"$\times$ \textbf{Pathwise W-CFM:} Velocity-averaging collapse",
                  fontsize=8.2, color="#A62B1F", loc="left", pad=3)
    ax2.set_title(r"$\checkmark$ \textbf{Constrained Endpoint-MMD (Ours)}",
                  fontsize=8.2, color=C_TEAL, loc="left", pad=3)
    p = os.path.join(OUT_DIR, "sub_c_flow_ode_comparison.pdf")
    fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    pdf_to_outlined_svg(p, p.replace(".pdf", ".svg"))
    print("Saved 3 standalone Times New Roman vector sub-panels (PDF + outlined SVG)")


def build_latex_equation_svg_pack():
    eq_dir = os.path.join(OUT_DIR, "latex_equations_svg")
    os.makedirs(eq_dir, exist_ok=True)
    equations = {
        "eq01_block_loop": r"k \rightarrow k+1:\;\pi_k \leftarrow \pi_{k+1}",
        "eq02_obs_state": r"\bm{x} = \Omega(\bm{s})",
        "eq03_terminal_risk": r"\widehat{R}_{\mathrm{T}}(\bm{x},\bm{a}) = \widehat{F}_H(\bm{x},\bm{a})",
        "eq04_replay_pools": r"\mathcal{D}_{\mathrm{rec}}\;(1-p_{\mathrm{haz}}),\quad \mathcal{D}_{\mathrm{haz}}\;(e_n=1)",
        "eq05_candidate_utility": r"\widehat{f}_i = \widehat{Q}(\bm{x},\bm{a}_i) - \beta \widehat{R}_{\mathrm{T}}(\bm{x},\bm{a}_i)",
        "eq06_kl_softmax": r"p_{\bm{x},i}^{\star} = \frac{\exp(\widehat{f}_i/\eta)}{\sum_{j=1}^{N}\exp(\widehat{f}_j/\eta)}",
        "eq07_emmd_objective": r"\min_{\bm{\theta}}\;\mathrm{MMD}_{\kappa}^{2}\!\left(\nu_{\bm{x},N}(\bm{\theta}),P_{\bm{x},N}^{\star}\right)+\lambda_{\mathrm{anc}}D_{\bm{x}}^{2}(\bm{\theta},\bm{\theta}_k)",
        "eq08_trust_region": r"D_{\bm{x}}(\bm{\theta},\bm{\theta}_k) \leq \rho,\;\lambda_{\mathrm{anc}}",
        "eq09_prior_noise": r"\bm{z}_0 \sim \mathcal{N}(\bm{0},\bm{I}_{d_{\mathrm{a}}})",
        "eq10_direct_flow": r"\bm{a} = G_{\bm{\theta}}(\bm{x},\bm{z}_0)",
        "eq11_ucb_risk": r"\widehat{R}_{\mathrm{T}}(\bm{x},\bm{a}) = \min\!\left(1,\widehat{F}_{40}(\bm{x},\bm{a})+2\widehat{\sigma}_{40}(\bm{x},\bm{a})\right)",
        "eq12_theory_a": r"\varepsilon_F \leq \min\{1,H\varepsilon_{\mathrm{B}}\}",
        "eq13_theory_b": r"\widehat{G}(\bm{x}) \geq 0",
        "eq14_theory_c": r"\delta_{\mathrm{proj}}(\bm{x}),\; d_\pi \leq \sqrt{d_{\mathrm{a}}}\rho + \varepsilon_{\mathrm{cov}}",
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, expr in equations.items():
            tex = (
                "\\documentclass[border=1pt]{standalone}\n"
                "\\usepackage{amsmath}\n"
                "\\usepackage{newtxtext}\n"
                "\\usepackage{newtxmath}\n"
                "\\usepackage{bm}\n"
                "\\begin{document}\n"
                f"${expr}$\n"
                "\\end{document}\n"
            )
            tex_f = os.path.join(tmp, f"{name}.tex")
            with open(tex_f, "w") as f:
                f.write(tex)
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-output-directory", tmp, tex_f],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            pdf_f = os.path.join(tmp, f"{name}.pdf")
            svg_f = os.path.join(eq_dir, f"{name}.svg")
            pdf_to_outlined_svg(pdf_f, svg_f)
    print(f"Compiled {len(equations)} standalone Times New Roman LaTeX SVGs -> {eq_dir}")


if __name__ == "__main__":
    build_complete_figure()
    build_standalone_subpanels()
    build_latex_equation_svg_pack()
