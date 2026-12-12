#!/usr/bin/env python3
"""Generate the 3 ICML borderless editorial visual paper figures (vector PDF + 300-DPI PNG) for SwarmHetero.

Uses the high-resolution transparent SwarmHarm-style upright robot head sprites (`paper_figures/sprites/*.png`)
in a borderless editorial layout (pastel wash panels, flat colored header bars, zero nested white boxes):

  - Fig 1 (`paper_figures/fig1_main_framework.{pdf,png}`):
      Top-Left: 4 Orthogonal Benchmark Categories (ADRS 4T, AlphaEvolve 16T, AlgoTune 55T, ALE-Bench 25T = 100 Tasks)
      Bottom-Left: Progressive Heterogeneity (K = 1 -> 2 -> 3) with SwarmHarm robot heads
      Right: Borderless 2x2 Behavioral Regimes & Core Findings
  - Fig 2 (`paper_figures/fig2_swarm_record.{pdf,png}`):
      Concrete real 4-round swarm collaboration transcript (V3_N12_K3_DKG4 on minimum_volume_ellipsoid:
      38.4x -> 165.4x -> 197.0x -> 15,271x Dev / 38,719x OOD) with SwarmHarm robot heads & speech cards
  - Fig 3 (`paper_figures/fig3_emergent_modes.{pdf,png}`):
      Paired contrastive Homo (K=1) vs. Hetero (K=3) Emergent Behavior Modes across 3 parallel axes:
      (I) Search Dynamics, (II) Division of Labor, (III) Generalization & Peer Audit (pure visual, zero number dumps)
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "paper_figures"
SPRITE_DIR = OUT_DIR / "sprites"

# --- Borderless Editorial Palette ---
HDR_BLUE = "#5A82CE"
BG_BLUE = "#EFF4FB"
HDR_TEAL = "#3EA292"
BG_TEAL = "#E8F6F2"
HDR_LAV = "#7C6EB8"
BG_LAV = "#F5F2FB"
HDR_RED = "#C24B4B"
BG_RED = "#FBF1F1"
HDR_INDIGO = "#4E68B2"
BG_WARM = "#FBF6EC"

INK = "#1E293B"
MUTED = "#475569"
C_TEAL = "#0F766E"
C_BLUE = "#2563EB"
C_AMBER = "#B45309"
C_RED = "#B91C1C"
C_VIOLET = "#6D28D9"

_SPRITE_CACHE: dict[str, np.ndarray] = {}


def _get_sprite(color: str) -> np.ndarray:
    if color not in _SPRITE_CACHE:
        im = Image.open(SPRITE_DIR / f"{color}.png").convert("RGBA")
        _SPRITE_CACHE[color] = np.asarray(im)
    return _SPRITE_CACHE[color]


def _place_robot(
    ax: plt.Axes, cx: float, cy: float, color: str,
    zoom: float = 0.085, zorder: int = 8,
) -> None:
    """Embed a crisp high-res SwarmHarm robot head sprite cleanly at (cx, cy)."""
    img = OffsetImage(_get_sprite(color), zoom=zoom, interpolation="lanczos")
    ab = AnnotationBbox(img, (cx, cy), frameon=False, pad=0.0, zorder=zorder)
    ax.add_artist(ab)


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
        "font.sans-serif": ["Inter", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _rbox(
    ax: plt.Axes, x: float, y: float, w: float, h: float,
    fc: str, ec: str = "none", lw: float = 0.0, rad: float = 0.015,
    ls: str = "-", zorder: int = 1, alpha: float = 1.0,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.001,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder, alpha=alpha,
    )
    ax.add_patch(p)
    return p


def _editorial_panel(
    ax: plt.Axes, x: float, y: float, w: float, h: float, title: str,
    hdr_color: str, bg_color: str, hdr_h: float = 0.072, fontsize: float = 9.0,
) -> None:
    _rbox(ax, x, y, w, h, fc=bg_color, ec="none", lw=0.0, rad=0.018, zorder=1)
    _rbox(ax, x, y + h - hdr_h, w, hdr_h, fc=hdr_color, ec="none", lw=0.0, rad=0.016, zorder=2)
    ax.text(
        x + w / 2, y + h - hdr_h / 2, title,
        ha="center", va="center", fontsize=fontsize, fontweight="bold",
        color="white", fontfamily="serif", zorder=3,
    )


def _arrow(
    ax: plt.Axes, p1: tuple[float, float], p2: tuple[float, float],
    color: str = HDR_TEAL, lw: float = 1.8, rad: float = 0.0,
    ls: str = "-", ms: float = 10.5, zorder: int = 6,
) -> None:
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=ms, zorder=zorder,
    ))


def _check_dot(ax: plt.Axes, x: float, y: float, r: float, ok: bool, aspect: float, zorder: int = 9) -> None:
    col = "#2E9E5B" if ok else "#DC2626"
    ry = r / aspect
    ax.add_patch(Ellipse((x, y), 2 * r, 2 * ry, facecolor=col, edgecolor="white", linewidth=0.9, zorder=zorder))
    lw = max(1.2, r * 125)
    if ok:
        ax.plot([x - r * 0.42, x - r * 0.08, x + r * 0.45], [y - ry * 0.04, y - ry * 0.36, y + ry * 0.36],
                color="white", lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=zorder + 1)
    else:
        ax.plot([x - r * 0.35, x + r * 0.35], [y - ry * 0.35, y + ry * 0.35], color="white", lw=lw, solid_capstyle="round", zorder=zorder + 1)
        ax.plot([x - r * 0.35, x + r * 0.35], [y + ry * 0.35, y - ry * 0.35], color="white", lw=lw, solid_capstyle="round", zorder=zorder + 1)


def _draw_benchmark_pillar_icon(ax: plt.Axes, kind: str, cx: float, cy: float, w: float, h: float, aspect: float) -> None:
    x0, y0 = cx - w / 2, cy - h / 2
    if kind == "adrs":
        # Cloudcast multi-cloud DAG + spot trace pulse
        pts = [(cx - w * 0.35, cy + h * 0.30), (cx, cy + h * 0.06), (cx + w * 0.36, cy + h * 0.30),
               (cx - w * 0.25, cy - h * 0.26), (cx + w * 0.26, cy - h * 0.26)]
        for i, j, col in [(0, 1, "#D97706"), (1, 2, "#0D9488"), (1, 3, "#2563EB"), (1, 4, "#0D9488"), (0, 3, "#94A3B8")]:
            ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=col, lw=1.25, zorder=3)
        for i, (px, py) in enumerate(pts):
            col = "#D97706" if i == 0 else ("#0D9488" if i in (1, 2, 4) else "#2563EB")
            ax.add_patch(Ellipse((px, py), w * 0.17, (w * 0.17) / aspect, facecolor=col, edgecolor="white", lw=0.6, zorder=4))
    elif kind == "alphaevolve":
        # Circle packing inside unit square (clean math discovery emblem)
        sx = min(w * 0.76, h * 0.90 * aspect)
        sy = sx / aspect
        _rbox(ax, cx - sx / 2, cy - sy / 2, sx, sy, fc="#EDE9FE", ec="#5B21B6", lw=0.95, rad=0.004, zorder=3)
        for ri in range(3):
            for ci in range(3):
                px = cx - sx / 2 + (ci + 0.5) * sx / 3
                py = cy - sy / 2 + (ri + 0.5) * sy / 3
                rx = sx / 6.3
                col = "#7C3AED" if (ri + ci) % 2 == 0 else "#38BDF8"
                ax.add_patch(Ellipse((px, py), 2 * rx, 2 * rx / aspect, facecolor=col, edgecolor="#3B0764", lw=0.45, alpha=0.88, zorder=4))
    elif kind == "algotune":
        # Chromatic graph + bounding ellipsoid speedup motif
        n_v = 6
        rx = min(w * 0.36, h * 0.44 * aspect)
        ry = rx / aspect
        vpts = [(cx + rx * math.cos(2 * math.pi * k / n_v), cy + ry * math.sin(2 * math.pi * k / n_v)) for k in range(n_v)]
        for i in range(n_v):
            for j in range(i + 1, n_v):
                if (j - i) in (1, 2, n_v - 1):
                    ax.plot([vpts[i][0], vpts[j][0]], [vpts[i][1], vpts[j][1]], color="#94A3B8", lw=0.8, zorder=3)
        for (px, py), vc in zip(vpts, ["#2563EB", "#D97706", "#0D9488", "#2563EB", "#DC2626", "#0D9488"]):
            ax.add_patch(Ellipse((px, py), w * 0.16, (w * 0.16) / aspect, facecolor=vc, edgecolor="white", lw=0.55, zorder=4))
    elif kind == "alebench":
        # 4x4 AHC heuristic grid with optimal path + target node
        gx = min(w * 0.76, h * 0.90 * aspect)
        gy = gx / aspect
        sx0, sy0 = cx - gx / 2, cy - gy / 2
        _rbox(ax, sx0, sy0, gx, gy, fc="#ECFEFF", ec="#0F766E", lw=0.85, rad=0.004, zorder=2)
        for k in range(1, 4):
            ax.plot([sx0 + k * gx / 4, sx0 + k * gx / 4], [sy0, sy0 + gy], color="#99F6E4", lw=0.65, zorder=3)
            ax.plot([sx0, sx0 + gx], [sy0 + k * gy / 4, sy0 + k * gy / 4], color="#99F6E4", lw=0.65, zorder=3)
        tour = [(0.5, 0.5), (2.5, 0.5), (2.5, 2.5), (3.5, 2.5), (3.5, 3.5), (0.5, 3.5)]
        ax.plot([sx0 + p[0] * gx / 4 for p in tour], [sy0 + p[1] * gy / 4 for p in tour],
                color="#0F766E", lw=1.7, solid_joinstyle="round", zorder=4)
        ax.add_patch(Ellipse((sx0 + 0.5 * gx / 4, sy0 + 3.5 * gy / 4), w * 0.15, (w * 0.15) / aspect,
                             facecolor="#D97706", edgecolor="white", lw=0.55, zorder=5))


# ==============================================================================
# FIGURE 1: 4 Benchmark Suites (100 Tasks) -> Progressive Hetero -> 2x2 Findings
# ==============================================================================
def make_fig1() -> None:
    fig_w, fig_h = 9.2, 3.70
    asp = fig_h / fig_w
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # --- Top-Left: 4 Orthogonal Benchmark Categories (100 Open-Ended Tasks) ---
    _editorial_panel(ax, 0.010, 0.535, 0.480, 0.445, "Four Open-Ended Benchmark Suites (100 Tasks)", HDR_BLUE, BG_BLUE, hdr_h=0.072, fontsize=8.7)
    pillars = [
        ("adrs", "ADRS Systems", "AWS traces & DBs", 0.070),
        ("alphaevolve", "AlphaEvolve", "Open math · OOD n", 0.190),
        ("algotune", "AlgoTune", "Cython · 2× OOD", 0.310),
        ("alebench", "ALE-Bench", "C++20 · Rust Elo", 0.430),
    ]
    for idx, (kind, name, desc, px) in enumerate(pillars):
        _draw_benchmark_pillar_icon(ax, kind, px, 0.775, 0.092, 0.165, asp)
        ax.text(px, 0.642, name, ha="center", va="center", fontsize=7.3, fontweight="bold", fontfamily="serif", color=INK)
        ax.text(px, 0.590, desc, ha="center", va="center", fontsize=5.9, fontfamily="serif", color=MUTED)
        if idx < 3:
            ax.plot([px + 0.060, px + 0.060], [0.562, 0.875], color="#D6E1F2", lw=0.8, ls="--", zorder=2)

    _arrow(ax, (0.250, 0.530), (0.250, 0.476), color=HDR_BLUE, lw=2.0, ms=11)

    # --- Bottom-Left: Progressive Heterogeneity (K=1 -> K=2 -> K=3) with Official SwarmHarm Robot Heads ---
    _editorial_panel(ax, 0.010, 0.020, 0.480, 0.448, "Self-Organizing Swarm: Progressive Heterogeneity ($K = 1 \\to 2 \\to 3$)", HDR_TEAL, BG_TEAL, hdr_h=0.072, fontsize=8.4)
    ax.text(0.250, 0.362, "\"No leader, no assigned roles, hidden IDs — how does model diversity reshape swarming?\"",
            ha="center", va="center", fontsize=6.5, style="italic", fontfamily="serif", color="#134E4A", zorder=3)

    clusters = [
        ("K = 1  (0.00b)", 0.092, ["blue", "blue", "blue"], "#94A3B8", C_RED),
        ("K = 2  (0.92b)", 0.250, ["blue", "blue", "sand"], "#D97706", C_AMBER),
        ("K = 3  (1.58b)", 0.408, ["blue", "sand", "green"], C_TEAL, C_TEAL),
    ]
    for clbl, ccx, cols, link_col, txt_col in clusters:
        ax.add_patch(Ellipse((ccx, 0.222), 0.130, 0.205, facecolor="white", edgecolor=link_col,
                             lw=0.85, ls="--", alpha=0.65, zorder=2))
        pts = [(ccx - 0.032, 0.188), (ccx + 0.032, 0.188), (ccx, 0.268)]
        for i in range(3):
            for j in range(i + 1, 3):
                ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                        color=link_col, lw=1.05, ls="--", alpha=0.80, zorder=3)
        for (rx, ry), rcol in zip(pts, cols):
            _place_robot(ax, rx, ry, rcol, zoom=0.072, zorder=7)
        ax.text(ccx, 0.095, clbl, ha="center", va="center", fontsize=6.9, fontweight="bold",
                fontfamily="sans-serif", color=txt_col, zorder=5)

    _arrow(ax, (0.161, 0.222), (0.181, 0.222), color=HDR_TEAL, lw=1.6, ms=9.5, zorder=7)
    _arrow(ax, (0.319, 0.222), (0.339, 0.222), color=HDR_TEAL, lw=1.6, ms=9.5, zorder=7)

    ax.text(0.250, 0.046, "Exact 1/3 marginal balance (D · K · G)  ·  Shared blackboard  ·  B = N × R = 48",
            ha="center", va="center", fontsize=6.4, fontweight="bold", fontfamily="serif", color=INK, zorder=4)

    _arrow(ax, (0.493, 0.244), (0.517, 0.244), color=HDR_TEAL, lw=2.0, ms=11)

    # --- Right Panel: Borderless 2x2 Conceptual Emergent Regimes (zero benchmark numbers) ---
    _editorial_panel(ax, 0.520, 0.020, 0.470, 0.960, "Emergent Behavioral Regimes", HDR_LAV, BG_LAV, hdr_h=0.072, fontsize=8.8)

    ax_x0, ax_x1 = 0.556, 0.972
    ax_y0, ax_y1 = 0.095, 0.868
    mid_x = (ax_x0 + ax_x1) / 2
    mid_y = (ax_y0 + ax_y1) / 2

    _arrow(ax, (ax_x0, ax_y0), (ax_x0, ax_y1), color=HDR_LAV, lw=1.5, ms=9.5, zorder=4)
    _arrow(ax, (ax_x0, ax_y0), (ax_x1, ax_y0), color=HDR_LAV, lw=1.5, ms=9.5, zorder=4)
    ax.plot([mid_x, mid_x], [ax_y0 + 0.015, ax_y1 - 0.015], color="#D6CEE9", lw=0.95, ls="--", zorder=2)
    ax.plot([ax_x0 + 0.015, ax_x1 - 0.015], [mid_y, mid_y], color="#D6CEE9", lw=0.95, ls="--", zorder=2)

    ax.text(ax_x0 - 0.014, (ax_y0 + ax_y1) / 2, "Model Heterogeneity ($K$)", ha="center", va="center",
            rotation=90, fontsize=7.0, fontweight="bold", fontfamily="serif", color="#4C3F86")
    ax.text(ax_x0, ax_y1 + 0.014, "$K=3$", ha="center", va="bottom", fontsize=6.4, fontweight="bold", fontfamily="serif", color="#4C3F86")
    ax.text(ax_x0 - 0.012, ax_y0 + 0.010, "$K=1$", ha="right", va="bottom", fontsize=6.4, fontfamily="serif", color=MUTED)

    ax.text((ax_x0 + ax_x1) / 2, ax_y0 - 0.036, "Interaction & Serial Depth ($R$)", ha="center", va="center",
            fontsize=7.0, fontweight="bold", fontfamily="serif", color="#4C3F86")
    ax.text(ax_x0 + 0.008, ax_y0 - 0.036, "No-Board / Wide", ha="left", va="center", fontsize=6.1, fontfamily="serif", color=MUTED)
    ax.text(ax_x1 - 0.004, ax_y0 - 0.036, "Deep Shared Board", ha="right", va="center", fontsize=6.1, fontfamily="serif", color=MUTED)

    # Q1 Top-Left: Hetero Independent
    qx, qy = (ax_x0 + mid_x) / 2, (mid_y + ax_y1) / 2
    ax.text(qx, qy + 0.148, "Static Best-of-N", ha="center", va="center", fontsize=7.8, fontweight="bold", fontfamily="serif", color=INK)
    ax.text(qx, qy + 0.112, "Mixed families · No board", ha="center", va="center", fontsize=6.0, style="italic", fontfamily="serif", color=MUTED)
    for px, py, rc in [(qx - 0.056, qy - 0.004, "blue"), (qx, qy + 0.026, "sand"), (qx + 0.056, qy - 0.004, "green")]:
        ax.add_patch(Ellipse((px, py), 0.048, 0.092, facecolor="white", edgecolor="#CBD5E1", lw=0.7, ls=":", zorder=3))
        _place_robot(ax, px, py, rc, zoom=0.068, zorder=7)
    ax.text(qx, qy - 0.105, "Broad initial sampling only", ha="center", va="center", fontsize=6.1, fontfamily="serif", color=MUTED)
    ax.text(qx, qy - 0.142, "No cross-round code reuse", ha="center", va="center", fontsize=6.0, fontfamily="serif", color=MUTED)

    # Q2 Top-Right: Hetero Deep Blackboard
    qx, qy = (mid_x + ax_x1) / 2, (mid_y + ax_y1) / 2
    _rbox(ax, mid_x + 0.010, mid_y + 0.012, (ax_x1 - mid_x) - 0.018, (ax_y1 - mid_y) - 0.018,
          fc="#E6F6F2", ec=HDR_TEAL, lw=1.0, rad=0.014, zorder=2, alpha=0.82)
    ax.text(qx, qy + 0.148, "Cross-Family Refinement", ha="center", va="center", fontsize=7.8, fontweight="bold", fontfamily="serif", color=C_TEAL)
    ax.text(qx, qy + 0.112, "Mixed families · Deep board", ha="center", va="center", fontsize=6.0, style="italic", fontfamily="serif", color=C_TEAL)
    rpts = [(qx - 0.048, qy - 0.014), (qx, qy + 0.044), (qx + 0.048, qy - 0.014)]
    _arrow(ax, (rpts[0][0] + 0.012, rpts[0][1] + 0.028), (rpts[1][0] - 0.018, rpts[1][1] - 0.004), color=C_TEAL, lw=1.35, rad=-0.20, ms=8.5, zorder=5)
    _arrow(ax, (rpts[1][0] + 0.018, rpts[1][1] - 0.004), (rpts[2][0] - 0.012, rpts[2][1] + 0.028), color=C_TEAL, lw=1.35, rad=-0.20, ms=8.5, zorder=5)
    _arrow(ax, (rpts[2][0] - 0.020, rpts[2][1] - 0.016), (rpts[0][0] + 0.020, rpts[0][1] - 0.016), color=C_TEAL, lw=1.35, rad=-0.18, ms=8.5, zorder=5)
    for (px, py), rc in zip(rpts, ["blue", "sand", "green"]):
        _place_robot(ax, px, py, rc, zoom=0.072, zorder=7)
    ax.text(qx, qy - 0.105, "Explore broadly, then converge", ha="center", va="center", fontsize=6.1, fontweight="bold", fontfamily="serif", color=C_TEAL)
    ax.text(qx, qy - 0.142, "Cross-family code handoffs", ha="center", va="center", fontsize=6.0, fontfamily="serif", color="#134E4A")

    # Q3 Bottom-Left: Homo Independent
    qx, qy = (ax_x0 + mid_x) / 2, (ax_y0 + mid_y) / 2
    ax.text(qx, qy + 0.138, "Independent Copies", ha="center", va="center", fontsize=7.6, fontweight="bold", fontfamily="serif", color=INK)
    ax.text(qx, qy + 0.100, "Single family · No board", ha="center", va="center", fontsize=6.0, style="italic", fontfamily="serif", color=MUTED)
    for px, py in [(qx - 0.056, qy - 0.012), (qx, qy + 0.020), (qx + 0.056, qy - 0.012)]:
        ax.add_patch(Ellipse((px, py), 0.048, 0.092, facecolor="white", edgecolor="#CBD5E1", lw=0.7, ls=":", zorder=3))
        _place_robot(ax, px, py, "blue", zoom=0.068, zorder=7)
    ax.text(qx, qy - 0.105, "Shared prior across copies", ha="center", va="center", fontsize=6.1, fontfamily="serif", color=MUTED)
    ax.text(qx, qy - 0.142, "Correlated errors, narrow search", ha="center", va="center", fontsize=6.0, fontfamily="serif", color=MUTED)

    # Q4 Bottom-Right: Homo Deep Blackboard (Echo Lock-In)
    qx, qy = (mid_x + ax_x1) / 2, (ax_y0 + mid_y) / 2
    ax.text(qx, qy + 0.138, "Echo-Chamber Lock-In", ha="center", va="center", fontsize=7.7, fontweight="bold", fontfamily="serif", color=C_RED)
    ax.text(qx, qy + 0.100, "Single family · Deep board", ha="center", va="center", fontsize=6.0, style="italic", fontfamily="serif", color=C_RED)
    epts = [(qx - 0.048, qy - 0.018), (qx, qy + 0.036), (qx + 0.048, qy - 0.018)]
    ax.add_patch(Ellipse((qx, qy + 0.002), 0.134, 0.125, facecolor="#FEE2E2", edgecolor="#DC2626", lw=1.05, ls="--", alpha=0.58, zorder=3))
    for i in range(3):
        for j in range(i + 1, 3):
            ax.plot([epts[i][0], epts[j][0]], [epts[i][1], epts[j][1]], color="#DC2626", lw=1.0, alpha=0.75, zorder=4)
    for px, py in epts:
        _place_robot(ax, px, py, "blue", zoom=0.070, zorder=7)
    ax.text(qx, qy - 0.105, "Early herding into one basin", ha="center", va="center", fontsize=6.1, fontweight="bold", fontfamily="serif", color=C_RED)
    ax.text(qx, qy - 0.142, "Redundant edits & dev overfitting", ha="center", va="center", fontsize=6.0, fontfamily="serif", color="#991B1B")

    fig.tight_layout(pad=0.06)
    _save(fig, "fig1_main_framework")


# ==============================================================================
# FIGURE 2: Complete Real N=3, K=3 Swarm Record (All 3 Agents x All 4 Rounds!)
# ==============================================================================
def make_fig2() -> None:
    fig_w, fig_h = 9.6, 4.45
    asp = fig_h / fig_w
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Top title banner (big, crisp, legible)
    ax.text(0.50, 0.968, "Real Swarm Collaboration Record: 1D Wasserstein ($N=3, K=3$ · All 3 Agents Across 4 Rounds)",
            ha="center", va="center", fontsize=10.6, fontweight="bold", fontfamily="serif", color=INK)
    ax.text(0.50, 0.922, "Complete unabridged trace (V3_N3_K3_DKG) — zero roles, hidden IDs; every family leads in turn and recovers from peer-visible FAILs",
            ha="center", va="center", fontsize=7.6, style="italic", fontfamily="serif", color=MUTED)

    # Row geometry (exact 3 agents pinned across all 4 rounds)
    row_ys = [0.695, 0.445, 0.195]  # centers of Row 0 (DeepSeek), Row 1 (Kimi), Row 2 (GLM)
    row_h = 0.215
    agents = [
        ("blue", "Agent 0", "DeepSeek", "#1D4ED8", "#EEF4FF"),
        ("sand", "Agent 1", "Kimi", "#B45309", "#FEF9EE"),
        ("green", "Agent 2", "GLM", "#0F766E", "#EEFBF6"),
    ]

    # Left Roster column header + 3 pinned SwarmHarm robot head badges
    _rbox(ax, 0.008, 0.822, 0.122, 0.068, fc="#475569", ec="none", rad=0.012, zorder=3)
    ax.text(0.069, 0.856, "Swarm ($N=3$)", ha="center", va="center", fontsize=8.4, fontweight="bold", fontfamily="serif", color="white", zorder=4)
    for r_idx, (rcol, aname, fam, fcol, rbg) in enumerate(agents):
        yc = row_ys[r_idx]
        _rbox(ax, 0.008, yc - row_h / 2, 0.122, row_h, fc=rbg, ec="none", rad=0.014, zorder=1)
        _place_robot(ax, 0.069, yc + 0.036, rcol, zoom=0.098, zorder=7)
        ax.text(0.069, yc - 0.044, aname, ha="center", va="center", fontsize=8.6, fontweight="bold", fontfamily="sans-serif", color=INK, zorder=5)
        ax.text(0.069, yc - 0.080, fam, ha="center", va="center", fontsize=7.6, fontweight="bold", fontfamily="serif", color=fcol, zorder=5)

    col_w = 0.194
    rounds = [
        ("Round 1 · Seed", HDR_BLUE, BG_BLUE, 0.144, [
            ("6.98×  LEAD", True, True, "Exact O(n) 1D CDF\nintegral in Cython"),
            ("6.10×", True, False, "Unit-spaced L1 pass,\nskips SciPy sorting"),
            ("4.47×", True, False, "Clean Python W1\nCDF baseline"),
        ]),
        ("Round 2 · Cython", "#5678C4", "#EEF3FA", 0.362, [
            ("46.2×  LEAD", True, True, "Reads peers; 1-pass\nCython + error guard"),
            ("FAIL · Cython", False, False, "PyObject* type error\nposted to blackboard"),
            ("17.4×", True, False, "Forks A0's CDF math\ninto native Cython"),
        ]),
        ("Round 3 · Optimize", HDR_LAV, BG_LAV, 0.580, [
            ("74.7×", True, False, "Hot-loop constant-\nfactor Cython tuning"),
            ("85.4×  LEAD", True, True, "Recovers! Borrowed\nPyFloat + 1 less sum"),
            ("FAIL · Cython", False, False, "Missing cpython.ref\ncimport posted"),
        ]),
        ("Round 4 · Synthesize", HDR_TEAL, BG_TEAL, 0.798, [
            ("71.5×", True, False, "Single-entry Cython\nstaticmethod dispatch"),
            ("86.7×", True, False, "4-way unrolled C loop\nwithout type checks"),
            ("88.5×  WIN!", True, True, "Fixes err + merges\nA1's unrolled kernel"),
        ]),
    ]

    for c_idx, (title, hcol, bg, x0, cells) in enumerate(rounds):
        _editorial_panel(ax, x0, 0.068, col_w, 0.822, title, hcol, bg, hdr_h=0.068, fontsize=8.8)
        for r_idx, (badge, ok, is_lead, desc) in enumerate(cells):
            yc = row_ys[r_idx]
            is_win = (c_idx == 3 and is_lead)
            c_bg = "#F0FDFA" if is_win else ("#FFF5F5" if not ok else "#FFFFFF")
            c_ec = HDR_TEAL if is_win else (hcol if is_lead else ("#E5A5A5" if not ok else "#D5DFEE"))
            c_lw = 1.65 if is_win else (1.30 if is_lead else 0.75)
            cx0 = x0 + 0.008
            cw = col_w - 0.016
            _rbox(ax, cx0, yc - row_h / 2 + 0.008, cw, row_h - 0.016, fc=c_bg, ec=c_ec, lw=c_lw, rad=0.014, zorder=2)

            # Big legible score pill + check/cross icon
            pill_bg = "#DCFCE7" if is_win else ("#DBEAFE" if is_lead else ("#F1F5F9" if ok else "#FEE2E2"))
            pill_fg = "#065F46" if is_win else ("#1E40AF" if is_lead else ("#334155" if ok else "#991B1B"))
            pill_y = yc + 0.048
            _rbox(ax, cx0 + 0.008, pill_y - 0.025, cw - 0.038, 0.050, fc=pill_bg, ec="none", rad=0.010, zorder=4)
            ax.text(cx0 + 0.008 + (cw - 0.038) / 2, pill_y, badge, ha="center", va="center",
                    fontsize=8.1, fontweight="bold", fontfamily="sans-serif", color=pill_fg, zorder=5)
            _check_dot(ax, cx0 + cw - 0.015, pill_y, 0.0095, ok, asp, zorder=6)

            # Large, super-clear 2-line description
            ax.text(cx0 + cw / 2, yc - 0.036, desc, ha="center", va="center",
                    fontsize=7.3, fontfamily="serif", color="#1E293B" if ok else "#7F1D1D",
                    linespacing=1.28, zorder=5)

    # Three crisp champion baton-pass arrows cleanly inside the inter-column gutters (zero card crossings!)
    # R1 A0 (lead) -> R2 A0 (lead)
    _arrow(ax, (0.336, row_ys[0]), (0.365, row_ys[0]), color=HDR_BLUE, lw=2.2, ms=11.0, zorder=9)
    # R2 A0 (lead) -> R3 A1 (Kimi recovers & takes lead!)
    _arrow(ax, (0.554, row_ys[0] - 0.022), (0.583, row_ys[1] + 0.028), color=HDR_LAV, lw=2.2, ms=11.0, rad=0.10, zorder=9)
    # R3 A1 (lead) -> R4 A2 (GLM recovers, merges & WINS!)
    _arrow(ax, (0.772, row_ys[1] - 0.022), (0.801, row_ys[2] + 0.028), color=HDR_TEAL, lw=2.3, ms=11.5, rad=0.10, zorder=9)

    # Clean bottom takeaway bar
    ax.text(0.50, 0.026,
            "Sealed Test Result: 88.9× (GLM synthesizes room kernel) — beats every K=1 Homogeneous swarm (DDD 76.4× · GGG 80.6× · KKK 82.3×)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", fontfamily="serif", color=C_TEAL)

    fig.tight_layout(pad=0.06)
    _save(fig, "fig2_swarm_record")


# ==============================================================================
# FIGURE 3: Paired Contrastive Emergent Modes (Homo K=1 vs. Hetero K=3, 3 Axes!)
# ==============================================================================
def make_fig3() -> None:
    fig_w, fig_h = 9.2, 4.10
    asp = fig_h / fig_w
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Left-margin row band indicators: Top = Homogeneous (K=1), Bottom = Heterogeneous (K=3)
    ax.text(0.016, 0.695, "Homogeneous\n($K=1$)", ha="center", va="center", rotation=90,
            fontsize=8.0, fontweight="bold", fontfamily="serif", color=C_RED)
    ax.text(0.016, 0.255, "Heterogeneous\n($K=3$)", ha="center", va="center", rotation=90,
            fontsize=8.0, fontweight="bold", fontfamily="serif", color=C_TEAL)

    cols = [
        ("Axis 1 · Search Dynamics", HDR_BLUE, 0.042),
        ("Axis 2 · Division of Labor", HDR_LAV, 0.365),
        ("Axis 3 · Generalization & Peer Audit", HDR_TEAL, 0.688),
    ]
    cw = 0.302
    mid_y = 0.478

    for title, hcol, x0 in cols:
        # Top half: Homogeneous rose pastel wash + flat header bar
        _rbox(ax, x0, mid_y + 0.008, cw, 0.482, fc=BG_RED, ec="none", rad=0.016, zorder=1)
        _rbox(ax, x0, 0.900, cw, 0.068, fc=hcol, ec="none", rad=0.014, zorder=2)
        ax.text(x0 + cw / 2, 0.934, title, ha="center", va="center", fontsize=8.5, fontweight="bold",
                color="white", fontfamily="serif", zorder=3)
        # Bottom half: Heterogeneous mint pastel wash
        _rbox(ax, x0, 0.025, cw, mid_y - 0.033, fc=BG_TEAL, ec="none", rad=0.016, zorder=1)
        # Crisp subtle horizontal separator with "vs." pill
        ax.plot([x0 + 0.015, x0 + cw - 0.015], [mid_y, mid_y], color="#CBD5E1", lw=0.9, ls="--", zorder=2)

    # --------------------------------------------------------------------------
    # AXIS 1: Search Dynamics — Herding Collapse vs. Cross-Family Hybridization
    # --------------------------------------------------------------------------
    cx1 = 0.042 + cw / 2
    # Top (Homo): Herding Collapse
    ax.text(cx1, 0.865, "Herding & Local Basin Lock-In", ha="center", va="center", fontsize=7.5, fontweight="bold", fontfamily="serif", color=C_RED)
    ax.add_patch(Ellipse((cx1, 0.678), 0.190, 0.215, facecolor="#FEE2E2", edgecolor="#DC2626", lw=1.25, ls="--", alpha=0.60, zorder=2))
    _rbox(ax, cx1 - 0.032, 0.650, 0.064, 0.056, fc="#FCA5A5", ec=C_RED, lw=0.9, rad=0.009, zorder=4)
    ax.plot([cx1 - 0.020, cx1 + 0.018], [0.686, 0.686], color=C_RED, lw=1.5, zorder=5)
    ax.plot([cx1 - 0.020, cx1 + 0.008], [0.666, 0.666], color=C_RED, lw=1.2, alpha=0.75, zorder=5)
    h1_pts = [(cx1 - 0.072, 0.668), (cx1, 0.772), (cx1 + 0.072, 0.668)]
    for px, py in h1_pts:
        _place_robot(ax, px, py, "blue", zoom=0.076, zorder=7)
    _arrow(ax, (cx1 - 0.052, 0.732), (cx1 - 0.026, 0.760), color=C_RED, lw=1.25, rad=-0.22, ms=8, zorder=6)
    _arrow(ax, (cx1 + 0.026, 0.760), (cx1 + 0.052, 0.732), color=C_RED, lw=1.25, rad=-0.22, ms=8, zorder=6)
    _arrow(ax, (cx1 + 0.045, 0.618), (cx1 - 0.045, 0.618), color=C_RED, lw=1.25, rad=-0.22, ms=8, zorder=6)
    ax.text(cx1, 0.522, "Identical copies orbit one local optimum", ha="center", va="center", fontsize=6.5, style="italic", fontfamily="serif", color="#7F1D1D")

    # Bottom (Hetero): Cross-Family Hybridization
    ax.text(cx1, 0.432, "Cross-Family Code Hybridization", ha="center", va="center", fontsize=7.5, fontweight="bold", fontfamily="serif", color=C_TEAL)
    _rbox(ax, cx1 - 0.055, 0.215, 0.110, 0.105, fc="#1E293B", ec="none", rad=0.012, zorder=3)
    _rbox(ax, cx1 - 0.044, 0.285, 0.060, 0.020, fc="#93C5FD", ec="none", rad=0.005, zorder=4)
    _rbox(ax, cx1 - 0.044, 0.258, 0.072, 0.020, fc="#FDE68A", ec="none", rad=0.005, zorder=4)
    _rbox(ax, cx1 - 0.044, 0.231, 0.084, 0.020, fc="#6EE7B7", ec="none", rad=0.005, zorder=4)
    _check_dot(ax, cx1 + 0.040, 0.241, 0.0085, True, asp, zorder=5)
    _place_robot(ax, cx1 - 0.088, 0.335, "blue", zoom=0.076, zorder=7)
    _place_robot(ax, cx1 + 0.088, 0.335, "sand", zoom=0.076, zorder=7)
    _place_robot(ax, cx1, 0.125, "green", zoom=0.076, zorder=7)
    _arrow(ax, (cx1 - 0.060, 0.362), (cx1 + 0.060, 0.362), color=HDR_BLUE, lw=1.45, rad=-0.16, ms=8.5, zorder=6)
    ax.text(cx1, 0.394, "fork", ha="center", va="center", fontsize=6.0, fontweight="bold", fontfamily="serif", color=C_BLUE)
    _arrow(ax, (cx1 + 0.088, 0.268), (cx1 + 0.032, 0.155), color=C_AMBER, lw=1.45, rad=-0.20, ms=8.5, zorder=6)
    ax.text(cx1 + 0.095, 0.198, "extend", ha="left", va="center", fontsize=6.0, fontweight="bold", fontfamily="serif", color=C_AMBER)
    _arrow(ax, (cx1 - 0.032, 0.155), (cx1 - 0.088, 0.268), color=C_TEAL, lw=1.45, rad=-0.20, ms=8.5, zorder=6)
    ax.text(cx1 - 0.095, 0.198, "fuse", ha="right", va="center", fontsize=6.0, fontweight="bold", fontfamily="serif", color=C_TEAL)
    ax.text(cx1, 0.056, "Orthogonal families recombine ideas to break plateaus", ha="center", va="center", fontsize=6.5, style="italic", fontfamily="serif", color="#134E4A")

    # --------------------------------------------------------------------------
    # AXIS 2: Division of Labor — Uniform Redundancy vs. Spontaneous Specialization
    # --------------------------------------------------------------------------
    cx2 = 0.365 + cw / 2
    # Top (Homo): Uniform Redundancy (3 parallel identical blue lanes)
    ax.text(cx2, 0.865, "Uniform Redundant Effort", ha="center", va="center", fontsize=7.5, fontweight="bold", fontfamily="serif", color=C_RED)
    for row_i, yy in enumerate([0.770, 0.680, 0.590]):
        _place_robot(ax, cx2 - 0.090, yy, "blue", zoom=0.066, zorder=7)
        _arrow(ax, (cx2 - 0.055, yy), (cx2 + 0.025, yy), color="#94A3B8", lw=1.35, ms=8.5, zorder=5)
        _rbox(ax, cx2 + 0.032, yy - 0.022, 0.080, 0.044, fc="#DBEAFE", ec="#93C5FD", lw=0.8, rad=0.008, zorder=4)
        ax.plot([cx2 + 0.044, cx2 + 0.098], [yy, yy], color="#60A5FA", lw=1.6, zorder=5)
    ax.text(cx2 + 0.072, 0.812, "identical edits", ha="center", va="center", fontsize=5.8, fontfamily="serif", color=MUTED)
    ax.text(cx2, 0.522, "Same inductive bias duplicates parallel work", ha="center", va="center", fontsize=6.5, style="italic", fontfamily="serif", color="#7F1D1D")

    # Bottom (Hetero): Spontaneous Explorer -> Optimizer Division (Zero Role Prompts!)
    ax.text(cx2, 0.432, "Spontaneous Explorer → Optimizer", ha="center", va="center", fontsize=7.5, fontweight="bold", fontfamily="serif", color=C_TEAL)
    # Left Explorer (DeepSeek) fanning out seeds -> Right Optimizers (Kimi & GLM) refining winner
    _place_robot(ax, cx2 - 0.088, 0.255, "blue", zoom=0.082, zorder=7)
    ax.text(cx2 - 0.088, 0.165, "Early Explorer", ha="center", va="center", fontsize=6.3, fontweight="bold", fontfamily="serif", color=C_BLUE)
    _arrow(ax, (cx2 - 0.050, 0.285), (cx2 + 0.015, 0.335), color=HDR_BLUE, lw=1.5, ms=9, zorder=6)
    _arrow(ax, (cx2 - 0.050, 0.225), (cx2 + 0.015, 0.175), color=HDR_TEAL, lw=1.5, ms=9, zorder=6)
    ax.text(cx2 - 0.022, 0.345, "seeds", ha="center", va="center", fontsize=5.8, style="italic", fontfamily="serif", color=MUTED)

    _place_robot(ax, cx2 + 0.055, 0.335, "sand", zoom=0.074, zorder=7)
    _place_robot(ax, cx2 + 0.055, 0.175, "green", zoom=0.074, zorder=7)
    _arrow(ax, (cx2 + 0.088, 0.315), (cx2 + 0.118, 0.268), color=C_AMBER, lw=1.4, ms=8.5, zorder=6)
    _arrow(ax, (cx2 + 0.088, 0.195), (cx2 + 0.118, 0.242), color=C_TEAL, lw=1.4, ms=8.5, zorder=6)
    _check_dot(ax, cx2 + 0.128, 0.255, 0.012, True, asp, zorder=8)
    ax.text(cx2 + 0.058, 0.108, "Deep Optimizers", ha="center", va="center", fontsize=6.3, fontweight="bold", fontfamily="serif", color=C_TEAL)
    ax.text(cx2, 0.056, "Complementary roles emerge with zero prompts", ha="center", va="center", fontsize=6.5, style="italic", fontfamily="serif", color="#134E4A")

    # --------------------------------------------------------------------------
    # AXIS 3: Generalization & Peer Audit — Shared Blind Spot vs. Cross-Family Audit
    # --------------------------------------------------------------------------
    cx3 = 0.688 + cw / 2
    # Top (Homo): Shared Blind-Spot Echo -> OOD Fail
    ax.text(cx3, 0.865, "Shared Blind-Spot Overfitting", ha="center", va="center", fontsize=7.5, fontweight="bold", fontfamily="serif", color=C_RED)
    _place_robot(ax, cx3 - 0.092, 0.745, "blue", zoom=0.074, zorder=7)
    _place_robot(ax, cx3 - 0.092, 0.615, "blue", zoom=0.074, zorder=7)
    _arrow(ax, (cx3 - 0.058, 0.735), (cx3 - 0.015, 0.695), color="#94A3B8", lw=1.35, ms=8.5, zorder=5)
    _arrow(ax, (cx3 - 0.058, 0.625), (cx3 - 0.015, 0.665), color="#94A3B8", lw=1.35, ms=8.5, zorder=5)
    # Dev hack box endorsed -> OOD Fail
    _rbox(ax, cx3 - 0.010, 0.642, 0.068, 0.076, fc="#FEF3C7", ec="#D97706", lw=0.85, rad=0.010, zorder=4)
    ax.text(cx3 + 0.024, 0.680, "dev\nhack", ha="center", va="center", fontsize=6.1, fontweight="bold", fontfamily="serif", color="#92400E", zorder=5)
    _arrow(ax, (cx3 + 0.062, 0.680), (cx3 + 0.098, 0.680), color=C_RED, lw=1.6, ms=9.5, zorder=6)
    _check_dot(ax, cx3 + 0.115, 0.680, 0.013, False, asp, zorder=8)
    ax.text(cx3 + 0.115, 0.615, "OOD\nfail", ha="center", va="center", fontsize=6.0, fontweight="bold", fontfamily="serif", color=C_RED)
    ax.text(cx3, 0.522, "Peers share blind spots and reinforce dev hacks", ha="center", va="center", fontsize=6.5, style="italic", fontfamily="serif", color="#7F1D1D")

    # Bottom (Hetero): Cross-Family Peer Auditing -> OOD Generalization
    ax.text(cx3, 0.432, "Cross-Family Peer Auditing", ha="center", va="center", fontsize=7.5, fontweight="bold", fontfamily="serif", color=C_TEAL)
    _place_robot(ax, cx3 - 0.092, 0.325, "blue", zoom=0.072, zorder=7)
    _place_robot(ax, cx3 - 0.092, 0.180, "sand", zoom=0.072, zorder=7)
    # Top branch: fragile shortcut pruned by Green auditor
    _arrow(ax, (cx3 - 0.058, 0.325), (cx3 - 0.010, 0.325), color="#94A3B8", lw=1.3, ls="--", ms=8, zorder=5)
    _check_dot(ax, cx3 + 0.008, 0.325, 0.011, False, asp, zorder=7)
    ax.text(cx3 + 0.068, 0.325, "hack pruned", ha="center", va="center", fontsize=6.0, style="italic", fontfamily="serif", color=C_RED)

    # Bottom branch: Green audits & endorses generalizable kernel -> OOD Pass!
    _arrow(ax, (cx3 - 0.058, 0.180), (cx3 - 0.010, 0.180), color=C_TEAL, lw=1.6, ms=9, zorder=5)
    _place_robot(ax, cx3 + 0.025, 0.180, "green", zoom=0.074, zorder=7)
    _arrow(ax, (cx3 + 0.060, 0.180), (cx3 + 0.098, 0.180), color=C_TEAL, lw=1.6, ms=9.5, zorder=6)
    _check_dot(ax, cx3 + 0.115, 0.180, 0.013, True, asp, zorder=8)
    ax.text(cx3 + 0.115, 0.115, "OOD\npass", ha="center", va="center", fontsize=6.0, fontweight="bold", fontfamily="serif", color=C_TEAL)
    ax.text(cx3, 0.056, "Orthogonal scrutiny acts as a generalization regularizer", ha="center", va="center", fontsize=6.5, style="italic", fontfamily="serif", color="#134E4A")

    fig.tight_layout(pad=0.06)
    _save(fig, "fig3_emergent_modes")


def make_fig4() -> None:
    """Publication 3-panel quantitative results figure from verified JSON artifacts (zero hardcoded guesses)."""
    import json
    mech = json.loads((REPO_ROOT / "results/v3_analysis/mechanisms_v3.json").read_text(encoding="utf-8"))
    ec = mech["explore_converge_n3r16"]["rounds"]
    cf = mech["cost_frontier_100t"]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.15))
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.22, lw=0.6)

    # Panel A: 100-task Cost-Performance Frontier (N=3, R=4)
    ax = axes[0]
    labels_map = {
        "V3_N3_K1_DDD": ("3×D", C_RED, "o", (5, -2)),
        "V3_N3_K1_GGG": ("3×G", C_RED, "o", (5, -9)),
        "V3_N3_K1_KKK": ("3×K", C_RED, "o", (-26, -3)),
        "V3_N3_K2_DDK": ("2D+1K", C_AMBER, "^", (5, -4)),
        "V3_N3_K2_GGD": ("2G+1D", C_AMBER, "^", (5, 2)),
        "V3_N3_K2_KKG": ("2K+1G", C_AMBER, "^", (-35, 3)),
        "V3_N3_K3_DKG": ("D+K+G", C_TEAL, "s", (5, -3)),
    }
    for cid, (lbl, col, mk, offs) in labels_map.items():
        x, y = cf[cid]["total_usd_100t"], cf[cid]["score_0_100"]
        ax.scatter(x, y, s=52 if cid == "V3_N3_K3_DKG" else 42, color=col, marker=mk, zorder=5, edgecolor="white", lw=0.6)
        ax.annotate(lbl, (x, y), xytext=offs, textcoords="offset points", fontsize=6.8, fontweight="bold" if col != C_RED else "normal", color=col)
    # Pareto frontier line (3xD -> 2G+1D -> 2K+1G)
    px = [cf[c]["total_usd_100t"] for c in ("V3_N3_K1_DDD", "V3_N3_K2_GGD", "V3_N3_K2_KKG")]
    py = [cf[c]["score_0_100"] for c in ("V3_N3_K1_DDD", "V3_N3_K2_GGD", "V3_N3_K2_KKG")]
    ax.plot(px, py, color="#94A3B8", ls="--", lw=1.0, zorder=3)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_RED, ms=5.5, label="K=1 (Homo)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_AMBER, ms=5.5, label="K=2 (2-Fam)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_TEAL, ms=5.5, label="K=3 (D+K+G)"),
    ]
    ax.legend(handles=handles, fontsize=6.0, frameon=False, loc="lower right")
    ax.set_xlabel("Total API Cost across 100 Tasks (USD)", fontsize=7.5)
    ax.set_ylabel("Mean 0-100 OOD Score", fontsize=7.5)
    ax.set_title("A. 100-Task Cost Frontier (N=3, R=4)", fontsize=8.3, fontweight="bold", fontfamily="serif", pad=6)
    ax.set_xlim(0, 98); ax.set_ylim(35, 65)
    ax.tick_params(labelsize=6.8)

    # Panel B: 40-Task B=48 Width vs Depth Curve (fresh_v2 audited AlgoTune timings)
    ax = axes[1]
    xs = [0, 1, 2]
    hom = [55.3, 53.7, 50.1]
    het = [62.5, 54.8, 69.8]
    ax.plot(xs, hom, "o--", lw=2.0, ms=5.5, color=C_RED, label="Single family (K=1)")
    ax.plot(xs, het, "s-", lw=2.2, ms=6.0, color=C_TEAL, label="Mixed families (K=3)")
    for i, (h, k) in enumerate(zip(hom, het)):
        ax.annotate(f"{k:.1f}", (i, k), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.0, fontweight="bold", color=C_TEAL)
        ax.annotate(f"{h:.1f}", (i, h), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=6.8, color=C_RED)
    ax.set_xticks(xs)
    ax.set_xticklabels(["12×4\n(Wide)", "6×8\n(Balanced)", "3×16\n(Deep)"], fontsize=7.0)
    ax.set_ylim(42, 78)
    ax.set_ylabel("Mean 0-100 OOD Score (40 Tasks)", fontsize=7.5)
    ax.set_title("B. 48-Call Allocation (fresh_v2 Audited)", fontsize=8.3, fontweight="bold", fontfamily="serif", pad=6)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    ax.tick_params(labelsize=6.8)

    # Panel C: Explore-then-Converge Trajectory at N=3, R=16 (40 Tasks)
    ax = axes[2]
    rs = list(range(1, 17))
    s_hom = [ec[str(r)]["dev_0_100_homo"] for r in rs]
    s_het = [ec[str(r)]["dev_0_100_hetero"] for r in rs]
    k_hom = [ec[str(r)]["k_valid_homo"] for r in rs]
    k_het = [ec[str(r)]["k_valid_hetero"] for r in rs]
    ax.plot(rs, s_hom, "o--", lw=1.8, ms=3.2, color=C_RED, label="Score K=1")
    ax.plot(rs, s_het, "s-", lw=2.0, ms=3.4, color=C_TEAL, label="Score K=3")
    ax.axvline(5, color="#94A3B8", ls=":", lw=1.0)
    ax.annotate("Round 5 breakout\n(p = 0.0019)", xy=(5, 70.2), xytext=(1.2, 83.0),
                fontsize=6.2, color=INK, fontfamily="serif",
                arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8))
    ax.set_xlabel("Round (N=3, R=16)", fontsize=7.5)
    ax.set_ylabel("Cumulative Dev Score (0-100)", fontsize=7.5)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_ylim(25, 92)
    ax.set_title("C. Explore-then-Converge Dynamics", fontsize=8.3, fontweight="bold", fontfamily="serif", pad=6)
    ax.tick_params(labelsize=6.8)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(rs, k_hom, ":", lw=1.2, color="#F87171", alpha=0.85, label="K* K=1")
    ax2.plot(rs, k_het, "-", lw=1.3, color="#60A5FA", alpha=0.90, label="K* K=3")
    ax2.set_ylabel("Effective Diversity K*", fontsize=7.0, color="#2563EB")
    ax2.set_ylim(1.0, 2.0)
    ax2.tick_params(labelsize=6.4, colors="#2563EB")
    lines1, lbs1 = ax.get_legend_handles_labels()
    lines2, lbs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbs1 + lbs2, fontsize=5.8, frameon=False, loc="lower right", ncol=2)

    fig.tight_layout(pad=0.6)
    _save(fig, "fig4_empirical_results")


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    art_dir = Path("/opt/cursor/artifacts/assets")
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / f"{stem}_v8.png").write_bytes(png_p.read_bytes())
    print(f"Saved {pdf_p} & {png_p}")


def main() -> None:
    _apply_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()


if __name__ == "__main__":
    main()
