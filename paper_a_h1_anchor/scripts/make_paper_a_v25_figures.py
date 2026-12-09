"""Generate Paper A v25 publication figures from frozen archived TSVs (0 new model fits).

Updates for v25 (R09, R10, R11):
- Figure 1 (R09): 100% programmatic vector study-overview diagram (PDF + editable SVG + 600 dpi PNG;
  no generative-AI imagery), straight two-point K = 0 -> K = 5 comparison in Panel b Card 1 (no
  implied smooth curvature), and '3D HCC organoids' label in Panel b Card 3.
- Figure 2a (R10): Adds locked pan-cancer B2 (K = 5) point + marginal 95% CI (0.4729 [0.4546, 0.4854])
  directly at K = 5 (no horizontal line across K) and notes paired Dual - B2 (+0.050) in the callout.
- Figure 3 (R11): Scales Panel c x-axis ticks to x10^-3 (-3, -2, -1, 0, 1, 2) to eliminate crowding,
  and repositions Panel b's GDSC2 reconstruction-gap arrow & 6x1/7x1 schedule labels to eliminate
  arrow/text intersections.
- Figure 4 (R10): Adds exact-Dual-anchor post-hoc B2 rows for LIMORE and LICOB (from
  H1V2_B2_MATCHED_ORDER_AUDIT.tsv) and the same-anchor B2 row for LIMORE -> LICOB transfer (from
  H1V2_LICOB_DUAL_COMPLETE_S8.tsv), widens Interaction rho x-axis to accommodate +0.2482, and exports
  all 12 x 4 = 48 rows to tables/Figure_4_Source_Data.tsv.
- Supplementary Fig. S5: Regenerated cleanly from frozen H1V2_HCC_TKI_PAIRED_95CI.tsv.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "axes.edgecolor": "#2B2D42",
    "xtick.color": "#2B2D42",
    "ytick.color": "#2B2D42",
    "text.color": "#1F2937",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Unified Nature Communications-style color grammar
NAVY = "#2B4C7E"       # Dual (RNA + K) / CTRPv2 / LICOB
CORAL = "#D94A38"      # Anchor-only (K) / GDSC2 / LIMORE
TEAL = "#00897B"       # Single-plate / Transfer / PRISM20Q2
AMBER = "#C96A05"      # B2 scalar shift / Liver highlight / Reduced
PURPLE = "#725185"     # Dual vs Anchor-only
SLATE = "#53657A"      # RNA-only B1 / neutral rules
LIGHT_SLATE = "#94A3B8"
GRID = "#E5E7EB"
CHARCOAL = "#1F2937"
BG_SOFT = "#F8FAFC"

ROOT = Path(__file__).resolve().parents[1]
H1_SCORE = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h1_v2/score-a")
E2_SCORE = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h1_e2/e2-score-a")
TABLES = ROOT / "tables"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save(fig: plt.Figure, stem: str, dpi: int = 300, save_svg: bool = False) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08, facecolor="white")
    if save_svg:
        fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)


def panel_label(ax: plt.Axes, letter: str, x: float = -0.15, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=14.0, fontweight="bold",
            color=CHARCOAL, va="bottom", ha="left")


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.65, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


# ==============================================================================
# MAIN FIGURE 1 (R09): 100% Programmatic Vector Overview Diagram (PDF/SVG/600dpi PNG)
# ==============================================================================
def make_fig1_study_design() -> None:
    h1m = pd.read_csv(H1_SCORE / "H1V2_METRICS.tsv", sep="\t")
    b1_r = float(h1m[(h1m.study == "Tier1-macro") & (h1m.arm == "B1") & (h1m.metric == "within_drug_spearman") & (h1m.k == 5)].value.iloc[0])
    k0_r = float(h1m[(h1m.study == "Tier1-macro") & (h1m.arm == "H1-v2-Dual-Best") & (h1m.metric == "within_drug_spearman") & (h1m.k == 0)].value.iloc[0])
    k5_r = float(h1m[(h1m.study == "Tier1-macro") & (h1m.arm == "H1-v2-Dual-Best") & (h1m.metric == "within_drug_spearman") & (h1m.k == 5)].value.iloc[0])

    fig = plt.figure(figsize=(11.2, 6.35), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 56.8)
    ax.axis("off")

    def rbox(x, y, w, h, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, r=1.0, z=1):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        ax.add_patch(p)
        return p

    def chevron(cx, cy):
        ax.plot([cx - 0.85, cx + 0.55, cx - 0.85], [cy + 1.55, cy, cy - 1.55],
                color="#7B8BA1", lw=2.2, solid_capstyle="round", solid_joinstyle="round", zorder=5)

    # ---------- PANEL A HEADER ----------
    ax.text(1.4, 54.4, "a", fontsize=15.0, fontweight="bold", color=CHARCOAL, va="center", ha="left")
    ax.text(4.0, 54.4, "Anchor-Augmented Response Prediction (Unseen Sample, Fixed Library)",
            fontsize=12.4, fontweight="bold", color=CHARCOAL, va="center", ha="left")

    # Stage headers
    stages = [
        (11.8, "Training Reference"),
        (36.3, "Unseen Test Sample"),
        (61.5, "Response Matrix Completion"),
        (87.0, "Two Evaluation Axes"),
    ]
    for sx, stitle in stages:
        ax.text(sx, 50.8, stitle, fontsize=10.3, fontweight="bold", color="#1E293B", ha="center", va="center")

    # Stage chevrons
    for cx in (24.0, 48.2, 74.8):
        chevron(cx, 41.2)

    # ---- Stage 1: Training Reference (x: 1.8..22.2, y: 31.8..49.0) ----
    rbox(1.8, 32.0, 20.4, 17.0, fc="#FAFCFF", ec="#D5DFE9", lw=0.95, r=1.1, z=1)

    # RNA heatmap (left inside Stage 1)
    rng = np.random.default_rng(7)
    rna_cols = ["#2B4C7E", "#4D79A7", "#92B4D4", "#DCE7F2", "#F4C2A8", "#E07A5F", "#C84B31"]
    ax.text(6.6, 47.2, "RNA\nHeatmap", fontsize=8.3, fontweight="bold", color="#334155", ha="center", va="center", linespacing=1.08)
    hx0, hy0, cw, ch = 3.2, 37.6, 0.86, 0.92
    for r in range(8):
        for c in range(8):
            ci = int((r * 3 + c * 5 + int(rng.integers(0, 3))) % len(rna_cols))
            ax.add_patch(Rectangle((hx0 + c * cw, hy0 + r * ch), cw - 0.08, ch - 0.08,
                                   facecolor=rna_cols[ci], edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((hx0 - 0.08, hy0 - 0.08), 8 * cw + 0.08, 8 * ch + 0.08,
                           facecolor="none", edgecolor="#64748B", lw=0.75, zorder=4))
    ax.text(2.55, hy0 + 4 * ch, "RNA", fontsize=7.6, fontweight="bold", color=SLATE, rotation=90, ha="center", va="center")

    # Drug Response matrix (right inside Stage 1)
    resp_cols = ["#0F766E", "#2A9D8F", "#7CC6B8", "#D9ECE8", "#F7DFC4", "#E69F52", "#C96A05"]
    ax.text(16.4, 47.2, "Drug\nResponse", fontsize=8.3, fontweight="bold", color="#334155", ha="center", va="center", linespacing=1.08)
    dx0, dy0 = 12.6, 37.6
    for r in range(8):
        for c in range(9):
            ci = int((r * 2 + c * 4 + int(rng.integers(0, 2))) % len(resp_cols))
            ax.add_patch(Rectangle((dx0 + c * cw, dy0 + r * ch), cw - 0.08, ch - 0.08,
                                   facecolor=resp_cols[ci], edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((dx0 - 0.08, dy0 - 0.08), 9 * cw + 0.08, 8 * ch + 0.08,
                           facecolor="none", edgecolor="#64748B", lw=0.75, zorder=4))
    # Highlight 5 selected anchor columns inside response matrix
    ax.add_patch(Rectangle((dx0 - 0.14, dy0 - 0.14), 5 * cw + 0.18, 8 * ch + 0.20,
                           facecolor="none", edgecolor=NAVY, lw=1.35, zorder=5))

    # Pill below Stage 1
    rbox(2.7, 32.8, 18.6, 3.6, fc="#E8EFF7", ec="#B8C9DC", lw=0.85, r=0.8, z=3)
    ax.text(12.0, 34.6, "Training-selected anchors\n& locked model",
            fontsize=8.0, fontweight="bold", color="#1E3A5F", ha="center", va="center", linespacing=1.15)

    # ---- Stage 2: Unseen Test Sample (x: 25.8..46.8, y: 32.0..49.0) ----
    rbox(25.8, 32.0, 21.0, 17.0, fc="#FAFCFF", ec="#D5DFE9", lw=0.95, r=1.1, z=1)

    # Top minimal geometric sample icons (2D dish + 3D spheroid cluster)
    # 2D dish icon
    ax.add_patch(Ellipse((32.2, 46.2), 5.0, 1.9, facecolor="#E2EDF7", edgecolor=NAVY, lw=1.0, zorder=3))
    ax.add_patch(Ellipse((32.2, 46.6), 5.0, 1.5, facecolor="#F5F9FD", edgecolor=NAVY, lw=0.85, zorder=4))
    for cx, cy in [(31.0, 46.5), (32.1, 46.8), (33.3, 46.4), (31.8, 46.2), (32.8, 46.7)]:
        ax.add_patch(Circle((cx, cy), 0.28, facecolor=CORAL, edgecolor="white", lw=0.3, zorder=5))
    ax.text(32.2, 44.3, "2D cell line", fontsize=7.5, color=SLATE, ha="center", va="center")

    # 3D organoid icon
    ax.add_patch(Ellipse((40.4, 46.2), 4.6, 2.2, facecolor="#E6F4F1", edgecolor=TEAL, lw=1.0, zorder=3))
    for cx, cy, rad in [(39.4, 46.2, 0.58), (40.5, 46.6, 0.65), (41.4, 46.0, 0.52), (40.3, 45.7, 0.48)]:
        ax.add_patch(Circle((cx, cy), rad, facecolor="#2A9D8F", edgecolor="white", lw=0.45, alpha=0.9, zorder=4))
    ax.text(40.4, 44.3, "3D organoid", fontsize=7.5, color=SLATE, ha="center", va="center")

    # Down arrows to inputs
    for tx in (32.2, 40.4):
        ax.add_patch(FancyArrowPatch((tx, 43.4), (tx, 41.9), arrowstyle="-|>", mutation_scale=9,
                                     color="#7B8BA1", lw=1.0, zorder=4))

    # Left input: 5-anchor well strip
    rbox(27.0, 35.6, 10.6, 6.0, fc="white", ec="#94A3B8", lw=0.9, r=0.55, z=3)
    anchor_palette = [NAVY, TEAL, AMBER, CORAL, PURPLE]
    for col_i in range(5):
        for row_i in range(4):
            wx = 28.0 + col_i * 1.45
            wy = 36.6 + row_i * 1.25
            ax.add_patch(Circle((wx, wy), 0.42, facecolor=anchor_palette[col_i], edgecolor="white", lw=0.35, zorder=4))
    for col_i in range(2):
        for row_i in range(4):
            wx = 35.35 + col_i * 0.95
            wy = 36.6 + row_i * 1.25
            ax.add_patch(Circle((wx, wy), 0.30, facecolor="#CBD5E1", edgecolor="#94A3B8", lw=0.3, zorder=4))
    ax.text(32.3, 33.7, "K = 5 Anchor\nResponses", fontsize=8.0, fontweight="bold", color="#1E293B",
            ha="center", va="center", linespacing=1.12)

    # Right input: Baseline Gene Expression barcode
    bx0, by0, bw, bh = 40.0, 35.6, 4.4, 6.0
    rbox(bx0, by0, bw, bh, fc="white", ec="#94A3B8", lw=0.9, r=0.4, z=3)
    bar_cols = ["#2B4C7E", "#E07A5F", "#4D79A7", "#DCE7F2", "#C84B31", "#92B4D4", "#F4C2A8", "#2B4C7E", "#E07A5F", "#4D79A7"]
    for bi, bc in enumerate(bar_cols):
        ax.add_patch(Rectangle((bx0 + 0.35, by0 + 0.35 + bi * 0.53), bw - 0.70, 0.42,
                               facecolor=bc, edgecolor="none", zorder=4))
    ax.text(42.2, 33.7, "Baseline Gene\nExpression", fontsize=8.0, fontweight="bold", color="#1E293B",
            ha="center", va="center", linespacing=1.12)

    # ---- Stage 3: Response Matrix Completion (x: 49.8..73.2, y: 32.0..49.0) ----
    rbox(49.8, 32.0, 23.4, 17.0, fc="#FAFCFF", ec="#D5DFE9", lw=0.95, r=1.1, z=1)

    # Top prediction flow arches (clean vector curves from anchors + RNA into query panel)
    mx0, my0, m_cw, m_ch = 51.3, 36.2, 1.30, 1.38
    # 5 observed anchor columns
    for c in range(5):
        for r in range(5):
            alpha_v = 0.45 + 0.11 * ((r + c * 2) % 5)
            ax.add_patch(Rectangle((mx0 + c * m_cw, my0 + r * m_ch), m_cw - 0.14, m_ch - 0.14,
                                   facecolor=anchor_palette[c], alpha=alpha_v, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((mx0 - 0.12, my0 - 0.12), 5 * m_cw + 0.12, 5 * m_ch + 0.12,
                           facecolor="none", edgecolor=NAVY, lw=1.2, zorder=4))
    ax.text(mx0 + 2.5 * m_cw, my0 - 1.8, "K = 5\nMeasured", fontsize=7.7, fontweight="bold",
            color=NAVY, ha="center", va="center", linespacing=1.08)

    # Query block (fixed Q)
    qx0 = mx0 + 5 * m_cw + 0.85
    qw = 13.0
    qh = 5 * m_ch
    ax.add_patch(Rectangle((qx0, my0), qw, qh, facecolor="#EDF5FC", edgecolor=NAVY, lw=1.0, ls="--", zorder=3))
    for r in range(5):
        for c in range(9):
            q_val = (r * 3 + c * 2) % 5
            fc_q = ["#DCEBF9", "#C5DDF5", "#E8F2FC", "#B8D4F0", "#D3E6F8"][q_val]
            ax.add_patch(Rectangle((qx0 + 0.35 + c * 1.38, my0 + 0.18 + r * m_ch), 1.20, m_ch - 0.36,
                                   facecolor=fc_q, edgecolor="none", zorder=3.5))
    # Subtle predicted highlight row at top of matrix (unseen test sample)
    ax.add_patch(Rectangle((mx0 - 0.25, my0 + 4 * m_ch - 0.10), (qx0 + qw) - mx0 + 0.40, m_ch + 0.10,
                           facecolor="none", edgecolor=CORAL, lw=1.25, zorder=5))
    ax.text(qx0 + qw / 2, my0 + qh / 2, "Predicted\nFixed Query Panel (Q)",
            fontsize=7.7, fontweight="bold", color="#1E3A5F", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#B8C9DC", alpha=0.94), zorder=6)

    # Smooth vector transfer arrows across top of matrix
    for src_x, rad, col in [(mx0 + 1.0, -0.32, NAVY), (mx0 + 3.2, -0.28, TEAL), (mx0 + 5.2, -0.24, AMBER)]:
        ax.add_patch(FancyArrowPatch((src_x, my0 + qh + 0.25), (qx0 + 3.0 + (src_x - mx0) * 1.4, my0 + qh + 0.25),
                                     connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=9,
                                     color=col, lw=1.35, zorder=5))

    ax.text(qx0 + qw / 2, my0 - 1.8, "Unmeasured Query\nResponses (Fixed Q)",
            fontsize=8.0, fontweight="bold", color="#1E293B", ha="center", va="center", linespacing=1.12)

    # ---- Stage 4: Two Evaluation Axes (x: 76.2..98.4, y: 32.0..49.0) ----
    # Top axis card: Within-Sample Ranking
    rbox(76.2, 41.0, 22.2, 8.0, fc="#FAFCFF", ec="#D5DFE9", lw=0.95, r=1.0, z=1)
    ax.text(87.3, 47.6, "Within-Sample Ranking", fontsize=8.8, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    # Horizontal ranked bars
    bar_lens = [8.6, 7.6, 6.7, 5.9, 5.1, 3.6, 2.5]
    for bi, bl in enumerate(bar_lens):
        by = 46.1 - bi * 0.56
        fc = NAVY if bi < 5 else "#CBD5E1"
        ax.add_patch(Rectangle((79.4, by), bl, 0.38, facecolor=fc, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((79.1, 43.75), 9.4, 2.85, facecolor="none", edgecolor=TEAL, lw=0.9, ls=":", zorder=4))
    ax.text(89.3, 45.2, "Top-5\nshortlist", fontsize=7.4, fontweight="bold", color=TEAL, ha="left", va="center", linespacing=1.05)
    ax.text(87.3, 41.9, "Top-5 shortlist (NDCG@5, P@5)", fontsize=7.7, color=SLATE, ha="center", va="center")

    # Bottom axis card: Per-Drug Stratification
    rbox(76.2, 32.0, 22.2, 8.1, fc="#FAFCFF", ec="#D5DFE9", lw=0.95, r=1.0, z=1)
    ax.text(87.3, 38.8, "Per-Drug Stratification", fontsize=8.8, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    # Mini scatter + monotone line
    ax.plot([79.2, 79.2, 95.2], [37.7, 34.0, 34.0], color="#64748B", lw=0.9, zorder=3)
    sx_pts = np.linspace(80.2, 94.2, 9)
    sy_pts = 34.4 + 0.22 * (sx_pts - 80.2) + np.array([-0.15, 0.25, -0.2, 0.18, -0.1, 0.28, -0.18, 0.15, 0.08])
    ax.plot([80.0, 94.4], [34.45, 37.55], color=NAVY, lw=1.4, zorder=4)
    ax.scatter(sx_pts, sy_pts, s=16, color=TEAL, edgecolor="white", linewidth=0.4, zorder=5)
    ax.text(87.3, 32.9, "Sample order per drug (Spearman ρ)", fontsize=7.7, color=SLATE, ha="center", va="center")

    # ---------- PANEL B HEADER ----------
    ax.text(1.4, 28.9, "b", fontsize=15.0, fontweight="bold", color=CHARCOAL, va="center", ha="left")
    ax.text(4.0, 28.9, "Three Retrospective Evaluations", fontsize=12.4, fontweight="bold", color=CHARCOAL, va="center", ha="left")

    # ---- Panel b Card 1: Pan-Cancer 2D (x: 1.8..32.6, y: 1.2..26.5) ----
    rbox(1.8, 1.2, 30.8, 25.3, fc="#F5F8FC", ec="#CBD5E1", lw=1.0, r=1.2, z=1)
    ax.text(17.2, 24.6, "Pan-Cancer 2D", fontsize=10.5, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    ax.text(17.2, 22.3, "3 Screens, 938 Cell Lines", fontsize=8.9, color=SLATE, ha="center", va="center")

    # Embedded data-driven axes inside Card 1: STRICT two-point straight line (NO smooth curve!)
    ax_c1 = fig.add_axes([0.072, 0.085, 0.228, 0.275])
    ax_c1.set_facecolor("white")
    ax_c1.axhline(b1_r, color=SLATE, ls="--", lw=1.35, zorder=2)
    # Straight segment connecting K=0 to K=5 (no curved interpolation implying intermediate shape!)
    ax_c1.plot([0, 1], [k0_r, k5_r], color=NAVY, lw=2.3, zorder=3)
    ax_c1.scatter([0, 1], [k0_r, k5_r], s=58, color=NAVY, edgecolor="white", linewidth=0.9, zorder=5)
    ax_c1.set_xlim(-0.26, 1.28)
    ax_c1.set_ylim(0.24, 0.62)
    ax_c1.set_xticks([0, 1])
    ax_c1.set_xticklabels(["K = 0", "K = 5"], fontsize=8.8, fontweight="bold")
    ax_c1.set_yticks([0.3, 0.4, 0.5, 0.6])
    ax_c1.tick_params(axis="y", labelsize=8.2)
    ax_c1.set_ylabel("Per-drug Spearman ρ", fontsize=8.6, labelpad=3)
    ax_c1.grid(axis="y", color="#E5E7EB", lw=0.65, zorder=0)
    ax_c1.set_axisbelow(True)
    ax_c1.text(-0.02, k0_r + 0.048, f"K = 0: {k0_r:.2f}", fontsize=8.4, fontweight="bold", color=NAVY, ha="center", va="bottom")
    ax_c1.text(0.95, k5_r + 0.026, f"K = 5: {k5_r:.2f}", fontsize=8.6, fontweight="bold", color=NAVY, ha="center", va="bottom")
    ax_c1.text(0.56, b1_r - 0.024, f"RNA-only B1: {b1_r:.2f}", fontsize=8.1, color=SLATE, ha="center", va="top")

    # ---- Panel b Card 2: 2D Raw-Curve Subsampling (x: 34.6..65.4, y: 1.2..26.5) ----
    rbox(34.6, 1.2, 30.8, 25.3, fc="#F5F8FC", ec="#CBD5E1", lw=1.0, r=1.2, z=1)
    ax.text(50.0, 24.6, "2D Raw-Curve Subsampling", fontsize=10.5, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    ax.text(50.0, 22.3, "Multipoint: 42.6–58.1% Fewer Wells", fontsize=8.9, color=SLATE, ha="center", va="center")

    # Mini dose-response curve (left half of Card 2)
    ax_c2 = fig.add_axes([0.375, 0.112, 0.115, 0.232])
    ax_c2.set_facecolor("white")
    xs_d = np.linspace(-2.5, 1.5, 120)
    ys_d = 1.0 / (1.0 + np.exp(1.8 * (xs_d + 0.35)))
    ax_c2.plot(xs_d, ys_d, color=NAVY, lw=1.8, zorder=2)
    pts_x = np.linspace(-2.3, 1.3, 6)
    pts_y = 1.0 / (1.0 + np.exp(1.8 * (pts_x + 0.35)))
    ax_c2.scatter(pts_x, pts_y, s=26, color=AMBER, edgecolor="white", linewidth=0.5, zorder=4)
    ax_c2.set_xlim(-2.6, 1.6)
    ax_c2.set_ylim(-0.08, 1.12)
    ax_c2.set_xticks([])
    ax_c2.set_yticks([])
    ax_c2.set_xlabel("Log conc.", fontsize=7.6, labelpad=2)
    ax_c2.set_ylabel("Viability", fontsize=7.6, labelpad=2)
    ax.text(43.2, 3.3, "Dose-Response Curve", fontsize=8.3, fontweight="bold", color="#334155", ha="center", va="center")

    # Mini 96-well plate grid (right half of Card 2)
    px0, py0, pw, ph = 50.8, 6.2, 13.0, 12.6
    rbox(px0, py0, pw, ph, fc="white", ec="#64748B", lw=0.95, r=0.55, z=3)
    well_dx = (pw - 1.4) / 11.0
    well_dy = (ph - 1.4) / 7.0
    for r in range(8):
        for c in range(12):
            wx = px0 + 0.70 + c * well_dx
            wy = py0 + ph - 0.70 - r * well_dy
            if c < 5 and r < 6:
                fc = anchor_palette[c]
                ec = "white"
            elif c == 5 and r < 6:
                fc = "#334155"
                ec = "white"
            elif c == 6 and r < 6:
                fc = "#334155"
                ec = "white"
            else:
                fc = "#E2E8F0"
                ec = "#CBD5E1"
            ax.add_patch(Circle((wx, wy), 0.36, facecolor=fc, edgecolor=ec, lw=0.35, zorder=4))
    ax.text(px0 + pw / 2, 3.3, "≤ 1 × 96-well plate", fontsize=8.3, fontweight="bold", color=TEAL, ha="center", va="center")

    # ---- Panel b Card 3: Exploratory HCC Cohorts (x: 67.4..98.2, y: 1.2..26.5) ----
    rbox(67.4, 1.2, 30.8, 25.3, fc="#F5F8FC", ec="#CBD5E1", lw=1.0, r=1.2, z=1)
    ax.text(82.8, 24.6, "Exploratory HCC Cohorts", fontsize=10.5, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    ax.text(82.8, 22.3, "Within-Cohort & 2D → 3D Transfer", fontsize=8.9, color=SLATE, ha="center", va="center")

    # Left: LIMORE 2D monolayer dish schematic
    rbox(69.0, 12.2, 12.6, 8.2, fc="white", ec="#D5DFE9", lw=0.85, r=0.8, z=2)
    ax.text(75.3, 19.1, "2D HCC cell lines", fontsize=8.0, fontweight="bold", color=CORAL, ha="center", va="center")
    ax.add_patch(Ellipse((75.3, 15.2), 7.8, 3.0, facecolor="#FCEEEB", edgecolor=CORAL, lw=1.05, zorder=3))
    ax.add_patch(Ellipse((75.3, 15.8), 7.8, 2.3, facecolor="#FFF8F6", edgecolor=CORAL, lw=0.85, zorder=4))
    for cx, cy in [(73.1, 15.7), (74.5, 16.1), (75.8, 15.6), (77.1, 15.9), (74.0, 15.2), (76.3, 15.1)]:
        ax.add_patch(Ellipse((cx, cy), 0.95, 0.48, facecolor=CORAL, alpha=0.82, edgecolor="white", lw=0.3, zorder=5))

    # Right: LICOB 3D HCC organoids schematic (replaces '3D Matrigel'!)
    rbox(84.0, 12.2, 12.6, 8.2, fc="white", ec="#D5DFE9", lw=0.85, r=0.8, z=2)
    ax.text(90.3, 19.1, "3D HCC organoids", fontsize=8.0, fontweight="bold", color=TEAL, ha="center", va="center")
    # Clean dome + organoid spheres
    theta = np.linspace(0, np.pi, 60)
    dome_x = 90.3 + 4.1 * np.cos(theta)
    dome_y = 13.7 + 3.4 * np.sin(theta)
    dome_pts = np.column_stack([np.concatenate([[86.2], dome_x, [94.4]]), np.concatenate([[13.7], dome_y, [13.7]])])
    ax.add_patch(Polygon(dome_pts, closed=True, facecolor="#E6F4F1", edgecolor=TEAL, lw=1.05, zorder=3))
    for cx, cy, rad in [(88.6, 14.9, 0.72), (90.3, 15.8, 0.82), (91.9, 14.8, 0.68), (89.8, 14.4, 0.56), (91.2, 15.6, 0.52)]:
        ax.add_patch(Circle((cx, cy), rad, facecolor="#2A9D8F", edgecolor="white", lw=0.5, alpha=0.88, zorder=4))
        ax.add_patch(Circle((cx - 0.15, cy + 0.15), rad * 0.35, facecolor="#A7DFD7", edgecolor="none", zorder=5))

    # Transfer arrow between 2D and 3D boxes
    ax.add_patch(FancyArrowPatch((81.8, 16.2), (83.8, 16.2), arrowstyle="-|>", mutation_scale=10,
                                 color=NAVY, lw=1.4, zorder=6))

    # Within-cohort labels under boxes
    ax.text(75.3, 10.2, "LIMORE: 50 2D Lines", fontsize=8.2, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    ax.text(75.3, 8.3, "(Within-cohort Q = 60)", fontsize=7.6, color=SLATE, ha="center", va="center")
    ax.text(90.3, 10.2, "LICOB: 38 Donors", fontsize=8.2, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    ax.text(90.3, 8.3, "(Within-cohort Q = 68)", fontsize=7.6, color=SLATE, ha="center", va="center")

    # Bottom transfer pill
    rbox(68.2, 2.2, 29.2, 4.7, fc="#E4EDF7", ec="#B8C9DC", lw=0.9, r=0.85, z=3)
    ax.text(82.8, 5.45, "Transfer (LIMORE → LICOB): 53 shared drugs (Q = 45)",
            fontsize=7.15, fontweight="bold", color="#1E3A5F", ha="center", va="center")
    ax.text(82.8, 3.50, "0 target training donors + K = 5 test-donor anchors",
            fontsize=7.15, color="#334155", ha="center", va="center")

    save(fig, "fig1_study_design", dpi=600, save_svg=True)
    print("Saved programmatic vector Figure 1 (PDF + SVG + 600dpi PNG)")


# ==============================================================================
# MAIN FIGURE 2 (R10): Pan-Cancer K-Scaling (with B2 at K=5) + 53-Strata Forest
# ==============================================================================
def make_fig2_pancancer() -> None:
    h1m = pd.read_csv(H1_SCORE / "H1V2_METRICS.tsv", sep="\t")
    tis = pd.read_csv(H1_SCORE / "H1V2_PANCANCER_BY_TISSUE.tsv", sep="\t")

    fig = plt.figure(figsize=(8.8, 10.15))
    gs_top = fig.add_gridspec(1, 2, left=0.095, right=0.985, top=0.946, bottom=0.728, wspace=0.30)
    gs_bot = fig.add_gridspec(1, 3, left=0.255, right=0.985, top=0.598, bottom=0.118, wspace=0.11)

    ax_a1 = fig.add_subplot(gs_top[0, 0])
    ax_a2 = fig.add_subplot(gs_top[0, 1])
    style_axes(ax_a1, "y")
    style_axes(ax_a2, "y")

    ks = [0, 1, 3, 5, 8]
    for arm, label, col, mk in [
        ("H1-v2-Dual-Best", "Dual (RNA + K)", NAVY, "o"),
        ("H1-v2-AnchorOnly-Best", "Anchor-only (K)", CORAL, "s"),
    ]:
        sub_r = h1m[(h1m.study == "Tier1-macro") & (h1m.arm == arm) & (h1m.metric == "within_drug_spearman") & (h1m.k.isin(ks))].sort_values("k")
        sub_n = h1m[(h1m.study == "Tier1-macro") & (h1m.arm == arm) & (h1m.metric == "ndcg_at_5") & (h1m.k.isin(ks))].sort_values("k")
        ax_a1.plot(sub_r.k, sub_r.value, marker=mk, color=col, lw=2.3, ms=6.2, mec="white", mew=0.6, label=label, zorder=4)
        ax_a1.fill_between(sub_r.k, sub_r.lo95, sub_r.hi95, color=col, alpha=0.15, zorder=2)
        ax_a2.plot(sub_n.k, sub_n.value, marker=mk, color=col, lw=2.3, ms=6.2, mec="white", mew=0.6, zorder=4)
        ax_a2.fill_between(sub_n.k, sub_n.lo95, sub_n.hi95, color=col, alpha=0.15, zorder=2)

    b1_r = h1m[(h1m.study == "Tier1-macro") & (h1m.arm == "B1") & (h1m.metric == "within_drug_spearman") & (h1m.k == 5)].value.iloc[0]
    b1_n = h1m[(h1m.study == "Tier1-macro") & (h1m.arm == "B1") & (h1m.metric == "ndcg_at_5") & (h1m.k == 5)].value.iloc[0]
    b0_n = h1m[(h1m.study == "Tier1-macro") & (h1m.arm == "B0") & (h1m.metric == "ndcg_at_5") & (h1m.k == 5)].value.iloc[0]
    b2_r_row = h1m[(h1m.study == "Tier1-macro") & (h1m.arm == "B2") & (h1m.metric == "within_drug_spearman") & (h1m.k == 5)].iloc[0]

    # R10: Add B2 (K = 5) point + marginal 95% CI strictly at K = 5 (NO horizontal line across K!)
    ax_a1.errorbar(
        [5.0], [b2_r_row.value],
        yerr=[[b2_r_row.value - b2_r_row.lo95], [b2_r_row.hi95 - b2_r_row.value]],
        fmt="D", color=AMBER, ms=6.3, mec="white", mew=0.65, lw=1.7, capsize=3.0,
        label="B2 shift (K = 5)", zorder=6,
    )

    ax_a1.axhline(b1_r, ls="--", color=SLATE, lw=1.35, label="RNA-only B1")
    ax_a2.axhline(b1_n, ls="--", color=SLATE, lw=1.35)
    ax_a2.axhline(b0_n, ls=":", color=LIGHT_SLATE, lw=1.25)
    for ax in (ax_a1, ax_a2):
        ax.axvline(5, ls=":", color=TEAL, lw=1.35, alpha=0.9)
        ax.set_xticks(ks)
        ax.set_xlim(-0.4, 8.45)
        ax.set_xlabel("Measured anchors, K", fontsize=9.8)

    ax_a1.set_ylabel("Per-drug Spearman ρ (95% CI)", fontsize=9.8)
    ax_a2.set_ylabel("Top-5 NDCG@5 (95% CI)", fontsize=9.8)
    ax_a1.set_ylim(-0.04, 0.74)
    ax_a2.set_ylim(0.9394, 0.9630)
    ax_a1.set_title("Per-drug stratification", loc="left", pad=8, fontsize=10.6)
    ax_a2.set_title("Within-sample top-5 ranking", loc="left", pad=8, fontsize=10.6)
    panel_label(ax_a1, "a", x=-0.20, y=1.12)
    fig.text(0.095, 0.974, "Pan-cancer anchor scaling across 3 screens (n = 938 distinct lines; fixed query panel Q = 60)",
             fontsize=10.2, fontweight="bold", color=CHARCOAL, ha="left", va="bottom")

    ax_a1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower right", fontsize=8.45,
                 borderpad=0.35, labelspacing=0.28)
    ax_a1.annotate("K = 5 Dual paired Δρ\n+0.169 vs B1 | +0.050 vs B2\n(+0.164 vs matched K = 0)",
                   xy=(5, 0.530), xytext=(-0.18, 0.596),
                   fontsize=8.5, fontweight="bold", color=NAVY, linespacing=1.15,
                   bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor=NAVY, lw=0.75),
                   arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1))

    ax_a2.text(-0.15, b0_n - 0.0009, "B0 mean\n(0.944)", fontsize=8.6, color=SLATE, va="top", ha="left", linespacing=1.05)
    ax_a2.annotate("K = 5 Dual paired ΔNDCG@5\n+0.0052 vs B1 | +0.0032 vs K = 0\n(hits: 3.25 → 3.32 / 5)",
                   xy=(5, 0.9571), xytext=(1.95, 0.9402),
                   fontsize=9.0, fontweight="bold", color=NAVY,
                   bbox=dict(boxstyle="round,pad=0.26", facecolor="#EFF6FF", edgecolor=NAVY, lw=0.75),
                   arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.15))

    # Panel b: 3-Screen Faceted Forest of All 53 Evaluable Strata
    sub_t = tis[(tis.arm == "H1-v2-Dual-Best") & (tis.k == 5) & (tis.metric == "within_drug_spearman")].dropna(subset=["delta_vs_bsimple"])
    t_agg = sub_t.groupby("tissue").agg(mean_d=("delta_vs_bsimple", "mean")).sort_values("mean_d")
    tissues = list(t_agg.index)
    y_pos = np.arange(len(tissues))

    screens = [("CTRPv2", NAVY), ("GDSC2", CORAL), ("PRISM20Q2", TEAL)]
    for s_idx, (sc, col) in enumerate(screens):
        ax = fig.add_subplot(gs_bot[0, s_idx])
        style_axes(ax, "x")
        ss = sub_t[sub_t.study == sc]
        present = set(ss.tissue)
        n_str = len(ss)
        n_sig = int((ss.delta_lo95 > 0).sum())

        for yi in y_pos:
            if yi % 2 == 1:
                ax.axhspan(yi - 0.5, yi + 0.5, color=BG_SOFT, zorder=0)
        if "liver" in tissues:
            ly = tissues.index("liver")
            ax.axhspan(ly - 0.48, ly + 0.48, facecolor="#FEF3C7", edgecolor="#F59E0B", lw=0.8, zorder=1)
        ax.axvline(0.0, color=SLATE, ls="--", lw=1.1, zorder=2)

        for yi, t_name in enumerate(tissues):
            if t_name not in present:
                ax.text(0.42, yi, "n/e", va="center", ha="center",
                        fontsize=8.5, style="italic", color="#94A3B8", zorder=3)

        for _, r in ss.iterrows():
            yi = tissues.index(r.tissue)
            val, lo, hi = r.delta_vs_bsimple, r.delta_lo95, r.delta_hi95
            sig = lo > 0
            ax.errorbar(val, yi, xerr=[[val - lo], [hi - val]],
                        fmt="o", color=col,
                        mfc=(col if sig else "white"), mec=col, mew=1.35,
                        ms=5.6, lw=1.45, capsize=2.2, zorder=4)
            if r.tissue == "liver":
                ax.text(hi + 0.028, yi, f"n={int(r.n_groups)}", va="center", ha="left",
                        fontsize=8.4, fontweight="bold", color="#92400E", zorder=5)

        ax.set_yticks(y_pos)
        if s_idx == 0:
            clean_names = []
            for t in tissues:
                if t == "cns/brain":
                    clean_names.append("CNS/Brain")
                elif t == "peripheral nervous system":
                    clean_names.append("Peripheral Nervous")
                elif t == "bladder/urinary tract":
                    clean_names.append("Bladder/Urinary")
                elif t == "ovary/fallopian tube":
                    clean_names.append("Ovary/Fallopian")
                elif t == "esophagus/stomach":
                    clean_names.append("Esophagus/Stomach")
                else:
                    clean_names.append(t.title())
            ax.set_yticklabels(clean_names, fontsize=9.2)
            panel_label(ax, "b", x=-0.98, y=1.06)
        else:
            ax.set_yticklabels([])
        ax.set_ylim(-0.65, len(tissues) - 0.35)
        ax.set_xlim(-0.18, 1.22)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_xticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"], fontsize=8.8)
        ax.set_title(f"{sc}\n({n_str}/{n_str} > 0; {n_sig}/{n_str} CI > 0)", loc="left", pad=6, fontsize=9.5)
        if s_idx == 1:
            ax.set_xlabel("Paired Δ per-drug Spearman ρ (Dual K = 5 − RNA-only B1) [95% CI]", labelpad=7, fontsize=9.8)

    h_sig = plt.Line2D([], [], marker="o", color=CHARCOAL, mfc=CHARCOAL, mec=CHARCOAL, ms=6.0, lw=1.45, label="95% CI > 0 (35/53)")
    h_ns = plt.Line2D([], [], marker="o", color=CHARCOAL, mfc="white", mec=CHARCOAL, mew=1.4, ms=6.0, lw=1.45, label="95% CI spans 0 (18/53)")
    h_liv = Rectangle((0, 0), 1, 1, facecolor="#FEF3C7", edgecolor="#F59E0B", lw=0.9, label="Liver strata")
    h_ne = plt.Line2D([], [], marker="none", ls="none", label="n/e: <10 lines (uneval.)")
    fig.legend(handles=[h_sig, h_ns, h_liv, h_ne], frameon=True, facecolor="white", edgecolor="#CBD5E1",
               loc="lower center", bbox_to_anchor=(0.62, 0.008), ncol=2,
               fontsize=9.3, handletextpad=0.45, columnspacing=1.6, borderpad=0.42)

    fig.text(0.255, 0.646, "Paired Δ per-drug ρ across all 53 evaluable tissue-screen strata (53/53 > 0; 35/53 paired 95% CI > 0)",
             fontsize=9.6, fontweight="bold", color=CHARCOAL, ha="left", va="bottom")

    save(fig, "fig2_pancancer_anchor_utility")
    print("Saved updated Figure 2 (with B2 K = 5 point + marginal CI)")


# ==============================================================================
# MAIN FIGURE 3 (R11): 2D Well-Budget Curves + Clean Labels & x10^-3 Ticks
# ==============================================================================
def make_fig3_compression() -> None:
    e2m = pd.read_csv(E2_SCORE / "E2_METRICS.tsv", sep="\t")
    post = pd.read_csv(TABLES / "E2_POSTHOC_PAIRED_CONTRASTS.tsv", sep="\t")

    fig = plt.figure(figsize=(9.0, 9.25))
    gs_ctrp = fig.add_gridspec(2, 1, left=0.088, right=0.420, top=0.896, bottom=0.492, hspace=0.20)
    gs_zoom = fig.add_gridspec(2, 1, left=0.432, right=0.535, top=0.896, bottom=0.492, hspace=0.20)
    gs_gdsc = fig.add_gridspec(2, 1, left=0.638, right=0.985, top=0.896, bottom=0.492, hspace=0.20)
    gs_bot = fig.add_gridspec(1, 2, left=0.335, right=0.985, top=0.360, bottom=0.066, wspace=0.14)

    well_map_ctrp = {"Single-dose": 22, "Reduced-3pt": 42, "Reduced-6pt": 72, "Reduced-8pt": 92, "Full-curve-1rep": 92, "Full-curve": 172}
    well_map_gdsc = {"Single-dose": 17, "Reduced-3pt": 27, "Reduced-6pt": 42, "Full-curve": 47}
    sched_short_ctrp = {
        "Single-dose": ("1×2*", (-2, 5)),
        "Reduced-3pt": ("3×2 F", (0, 5)),
        "Reduced-6pt": ("6×2*", (-6, 5)),
        "Reduced-8pt": ("8×2 P", (2, 10)),
        "Full-curve": ("16×2\nRef", (-6, 5)),
    }
    # R11: widened horizontal offset between 6x1 (<20%) and 7x1 (Ref) so they never crowd
    sched_short_gdsc = {
        "Single-dose": ("1×1*", (2, 5)),
        "Reduced-3pt": ("3×1*", (0, 5)),
        "Reduced-6pt": ("6×1\n<20%", (-11, 5)),
        "Full-curve": ("7×1\nRef", (6, 5)),
    }
    legend_handles, legend_labels = [], []

    def plot_screen(screen: str, gs_spec, wmap: dict[str, int], n_lin: int, letter: str):
        ax_n = fig.add_subplot(gs_spec[0, 0])
        ax_r = fig.add_subplot(gs_spec[1, 0], sharex=ax_n)
        style_axes(ax_n, "y")
        style_axes(ax_r, "y")

        order = [k for k in wmap.keys() if k != "Full-curve-1rep"]
        r1_store = {"ndcg_at_5": {}, "within_drug_spearman": {}}
        r8_store = {"ndcg_at_5": {}, "within_drug_spearman": {}}
        min_ndcg_lo = 1.0

        for arm, col, mk, lab in [("Dual", NAVY, "o", "Dual (RNA + K = 5)"), ("AnchorOnly", CORAL, "s", "Anchor-only (K = 5)")]:
            xs = [wmap[c] for c in order]
            for ax, metric in [(ax_n, "ndcg_at_5"), (ax_r, "within_drug_spearman")]:
                ys, elo, ehi = [], [], []
                for c in order:
                    r = e2m[(e2m.screen == screen) & (e2m.scope == "primary") & (e2m.level == "study") &
                            (e2m.arm == arm) & (e2m.condition == c) & (e2m.metric == metric)].iloc[0]
                    ys.append(r.value); elo.append(r.value - r.lo95); ehi.append(r.hi95 - r.value)
                    if metric == "ndcg_at_5":
                        min_ndcg_lo = min(min_ndcg_lo, float(r.lo95))
                    if screen == "CTRPv2" and c == "Reduced-8pt":
                        r8_store[metric][arm] = r
                h_line = ax.errorbar(xs, ys, yerr=[elo, ehi], marker=mk, color=col, lw=2.0, ms=6.0,
                                     mec="white", mew=0.6, capsize=2.8, label=lab, zorder=4)
                if screen == "CTRPv2" and ax is ax_n:
                    legend_handles.append(h_line); legend_labels.append(lab)
                if arm == "Dual" and ax is ax_r:
                    sdict = sched_short_ctrp if screen == "CTRPv2" else sched_short_gdsc
                    for c, xv, yv, hi_e in zip(order, xs, ys, ehi):
                        txt, (dx, dy) = sdict[c]
                        ax.annotate(txt, xy=(xv, yv + hi_e), xytext=(dx, dy), textcoords="offset points",
                                    ha="center", va="bottom",
                                    fontsize=8.2, fontweight="bold", color=NAVY, linespacing=1.02, zorder=6)
                if screen == "CTRPv2":
                    r1 = e2m[(e2m.screen == screen) & (e2m.scope == "primary") & (e2m.level == "study") &
                             (e2m.arm == arm) & (e2m.condition == "Full-curve-1rep") & (e2m.metric == metric)].iloc[0]
                    r1_store[metric][arm] = r1
                    if metric == "ndcg_at_5":
                        min_ndcg_lo = min(min_ndcg_lo, float(r1.lo95))
                    sc_h = ax.scatter([92], [r1.value], marker="*", s=135, color=col, edgecolor=CHARCOAL, lw=0.65, zorder=7)
                    if ax is ax_n and arm == "Dual":
                        legend_handles.append(sc_h); legend_labels.append("16×1 (92w, PASS)")

        b1_vals, pub_vals = {}, {}
        for ax, metric in [(ax_n, "ndcg_at_5"), (ax_r, "within_drug_spearman")]:
            b1 = e2m[(e2m.screen == screen) & (e2m.scope == "primary") & (e2m.level == "study") &
                     (e2m.condition == "B1") & (e2m.metric == metric)].iloc[0].value
            pub = e2m[(e2m.screen == screen) & (e2m.scope == "primary") & (e2m.level == "study") &
                      (e2m.arm == "Dual") & (e2m.condition == "Published-anchor") & (e2m.metric == metric)].iloc[0].value
            b1_vals[metric] = b1
            pub_vals[metric] = pub
            hb = ax.axhline(b1, ls="--", color=SLATE, lw=1.3, zorder=2)
            hp = ax.axhline(pub, ls=":", color=NAVY, lw=1.45, alpha=0.85, zorder=2)
            if screen == "CTRPv2" and ax is ax_n:
                legend_handles.extend([hb, hp])
                legend_labels.extend(["RNA-only B1 (0w)", "Dual Published"])
            if screen == "CTRPv2":
                ax.axvspan(0, 96, color=TEAL, alpha=0.05, zorder=0)
                ax.axvline(96, ls="-.", color=TEAL, lw=1.3, alpha=0.9, zorder=2)
            else:
                ax.axvspan(13.5, 51.5, color=TEAL, alpha=0.05, zorder=0)

        ax_n.set_title(f"{screen} raw curves (n = {n_lin})", loc="left", pad=7, fontsize=10.3)
        panel_label(ax_n, letter, x=(-0.22 if screen == "CTRPv2" else -0.20), y=1.10)
        ax_n.set_ylabel("NDCG@5 (marginal CI)", fontsize=9.4)
        ax_r.set_ylabel("Per-drug ρ (marginal CI)", fontsize=9.4)
        ax_r.set_xlabel("Incremental wells / sample\n(5 anchors + 12 controls)", fontsize=9.0, labelpad=4)
        plt.setp(ax_n.get_xticklabels(), visible=False)

        if screen == "CTRPv2":
            y_lo = min(0.9315, min_ndcg_lo - 0.0018)
            ax_n.set_ylim(y_lo, 0.9630)
            ax_n.text(101, y_lo + 0.0012, "Single 96-well\nplate limit", color=TEAL, fontsize=8.4, va="bottom", fontweight="bold")
            ax_r.set_ylim(0.390, 0.718)
            ax_n.set_xlim(10, 186)

            ax_zn = fig.add_subplot(gs_zoom[0, 0], sharey=ax_n)
            ax_zr = fig.add_subplot(gs_zoom[1, 0], sharey=ax_r)
            for ax_z, metric in [(ax_zn, "ndcg_at_5"), (ax_zr, "within_drug_spearman")]:
                style_axes(ax_z, "y")
                ax_z.set_facecolor("#F6FBF9")
                for sp in ax_z.spines.values():
                    sp.set_visible(True)
                    sp.set_color(NAVY)
                    sp.set_linewidth(0.85)
                ax_z.axhline(b1_vals[metric], ls="--", color=SLATE, lw=1.1, zorder=1)
                ax_z.axhline(pub_vals[metric], ls=":", color=NAVY, lw=1.2, alpha=0.8, zorder=1)
                ax_z.axvline(0.54, color="#CBD5E1", lw=0.75, ls=":", zorder=1)

                d8 = r8_store[metric]["Dual"]; d1 = r1_store[metric]["Dual"]
                a8 = r8_store[metric]["AnchorOnly"]; a1 = r1_store[metric]["AnchorOnly"]
                ax_z.errorbar([0.20], [d8.value], yerr=[[d8.value - d8.lo95], [d8.hi95 - d8.value]],
                              fmt="o", color=NAVY, ms=5.5, mec="white", mew=0.5, lw=1.55, capsize=2.4, zorder=4)
                ax_z.errorbar([0.40], [d1.value], yerr=[[d1.value - d1.lo95], [d1.hi95 - d1.value]],
                              fmt="*", color=NAVY, ms=9.2, mec=CHARCOAL, mew=0.5, lw=1.55, capsize=2.4, zorder=5)
                ax_z.errorbar([0.68], [a8.value], yerr=[[a8.value - a8.lo95], [a8.hi95 - a8.value]],
                              fmt="s", color=CORAL, ms=5.2, mec="white", mew=0.5, lw=1.55, capsize=2.4, zorder=4)
                ax_z.errorbar([0.88], [a1.value], yerr=[[a1.value - a1.lo95], [a1.hi95 - a1.value]],
                              fmt="*", color=CORAL, ms=9.2, mec=CHARCOAL, mew=0.5, lw=1.55, capsize=2.4, zorder=5)
                ax_z.set_xlim(0.03, 1.05)
                ax_z.tick_params(axis="y", left=False, labelleft=False)
                ax_z.set_xticks([0.30, 0.78])
                ax_z.tick_params(axis="x", length=0, pad=4)

            ax_zn.set_xticklabels([])
            ax_zn.set_title("92w split\n(8×2 | 16×1★)", fontsize=8.5, fontweight="bold", color=NAVY, pad=5, linespacing=1.08)
            ax_zr.set_xticklabels(["Dual", "Anch."], fontsize=8.4, fontweight="bold")
            ax_zr.set_xlabel("92w arms", fontsize=8.6, color=NAVY, labelpad=6)
        else:
            y_lo = min(0.9370, min_ndcg_lo - 0.0028)
            ax_n.set_ylim(y_lo, 0.9552)
            ax_n.text(14.8, y_lo + 0.0007, "All schedules ≤ 1 plate (47w ref)",
                      color="#065F46", fontsize=8.4, va="bottom", fontweight="bold")
            ax_r.set_ylim(0.165, 0.630)
            ax_n.set_xlim(13.5, 51.5)
            # R11: Vertical double-headed gap indicator in clean open space at x=33.2 between
            # Dual Full-curve (0.3896) and Dual Published (0.4533), completely clear of 6x1 & 7x1!
            full_r = float(e2m[(e2m.screen == "GDSC2") & (e2m.scope == "primary") & (e2m.level == "study") &
                               (e2m.arm == "Dual") & (e2m.condition == "Full-curve") & (e2m.metric == "within_drug_spearman")].value.iloc[0])
            ax_r.plot([31.5, 47.0], [full_r, full_r], ls=":", color=CORAL, lw=0.95, alpha=0.85, zorder=2)
            ax_r.annotate("", xy=(33.0, pub_vals["within_drug_spearman"]), xytext=(33.0, full_r),
                          arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.25), zorder=5)
            ax_r.annotate("Reconst. gap:\n−0.064 (76.2%)", xy=(33.0, 0.456), xytext=(24.2, 0.562),
                          ha="center", va="center", fontsize=8.3, fontweight="bold", color=NAVY,
                          bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=NAVY, lw=0.7),
                          arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0, connectionstyle="arc3,rad=-0.12"))

    plot_screen("CTRPv2", gs_ctrp, well_map_ctrp, 271, "a")
    plot_screen("GDSC2", gs_gdsc, well_map_gdsc, 679, "b")

    fig.legend(legend_handles, legend_labels, loc="upper center", bbox_to_anchor=(0.535, 0.988),
               ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.0, columnspacing=1.2)
    fig.text(0.535, 0.412, "Schedule key: P = PASS (shortlist gate met; Δρ CI spans 0),  * = PASS* (shortlist met; ρ lower),  F = Fail,  <20% = <20% well savings",
             fontsize=8.5, color="#475569", ha="center", va="center")

    contrasts = [
        ("equal_92_well", "CTRPv2", "Dual/Full-curve-1rep", "Dual/Reduced-8pt", "CTRPv2 Dual: 16×1 − 8×2"),
        ("equal_92_well", "CTRPv2", "AnchorOnly/Full-curve-1rep", "AnchorOnly/Reduced-8pt", "CTRPv2 Anchor: 16×1 − 8×2"),
        ("vs_published_anchor", "CTRPv2", "Dual/Full-curve", "Dual/Published-anchor", "CTRPv2 Dual: Full (172w) − Pub"),
        ("vs_published_anchor", "CTRPv2", "Dual/Reduced-8pt", "Dual/Published-anchor", "CTRPv2 Dual: 8×2 (92w) − Pub"),
        ("vs_published_anchor", "CTRPv2", "Dual/Single-dose", "Dual/Published-anchor", "CTRPv2 Dual: 1×2 (22w) − Pub"),
        ("vs_published_anchor", "GDSC2", "Dual/Full-curve", "Dual/Published-anchor", "GDSC2 Dual: Full (47w) − Pub"),
        ("vs_published_anchor", "GDSC2", "Dual/Reduced-3pt", "Dual/Published-anchor", "GDSC2 Dual: 3×1 (27w) − Pub"),
        ("vs_published_anchor", "GDSC2", "Dual/Single-dose", "Dual/Published-anchor", "GDSC2 Dual: 1×1 (17w) − Pub"),
    ]
    y_coords = [8.2, 7.2, 5.5, 4.5, 3.5, 2.0, 1.0, 0.0]

    for col_idx, (metric, xlab, title_c, letter, xlim) in enumerate([
        ("ndcg_at_5", "Paired ΔNDCG@5 (×10⁻³) [95% CI]", "Paired ranking (ΔNDCG@5)", "c", (-0.0038, 0.0030)),
        ("within_drug_spearman", "Paired Δ per-drug ρ [95% CI]", "Paired stratification (Δρ)", "d", (-0.114, 0.032)),
    ]):
        ax = fig.add_subplot(gs_bot[0, col_idx])
        style_axes(ax, "x")
        for idx_y, yi in enumerate(y_coords):
            if idx_y % 2 == 1:
                ax.axhspan(yi - 0.45, yi + 0.45, color=BG_SOFT, zorder=0)
        ax.axhline(6.40, color="#94A3B8", lw=1.0, ls="-", zorder=2)
        ax.axhline(2.75, color="#CBD5E1", lw=0.8, ls=":", zorder=2)
        ax.axvline(0.0, color=SLATE, ls="--", lw=1.1, zorder=2)

        for yi, (aud, sc, a, b, lab) in zip(y_coords, contrasts):
            r = post[(post.audit == aud) & (post.screen == sc) & (post.level == "study") &
                     (post.arm_a == a) & (post.arm_b == b) & (post.metric == metric)].iloc[0]
            col = TEAL if aud == "equal_92_well" else (NAVY if sc == "CTRPv2" else CORAL)
            sig = (r.lo95 > 0) or (r.hi95 < 0)
            ax.errorbar(r.delta, yi, xerr=[[r.delta - r.lo95], [r.hi95 - r.delta]],
                        fmt="o", color=col, mfc=(col if sig else "white"), mec=col, mew=1.45,
                        ms=6.2, lw=1.85, capsize=2.8, zorder=4)

        if col_idx == 0:
            ax.text(xlim[0] - 0.0002, 8.85, "Equal 92-well allocation", fontsize=8.8,
                    fontweight="bold", color="#065F46", ha="right", va="bottom", clip_on=False)
            ax.text(xlim[0] - 0.0002, 6.08, "Subsampled vs. Published", fontsize=8.8,
                    fontweight="bold", color=NAVY, ha="right", va="bottom", clip_on=False)
            ax.set_yticks(y_coords)
            ax.set_yticklabels([c[4] for c in contrasts], fontsize=9.0)
            panel_label(ax, letter, x=-0.95, y=1.06)
        else:
            ax.set_yticks(y_coords)
            ax.set_yticklabels([])
            panel_label(ax, letter, x=-0.06, y=1.06)
            ax.annotate("", xy=(-0.0637, 2.52), xytext=(0.0, 2.52),
                        arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.3))
            ax.text(-0.0318, 2.63, "Reconst. −0.064 (76%)", ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold", color=CORAL)
            ax.annotate("", xy=(-0.0836, 1.50), xytext=(-0.0637, 1.50),
                        arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.3))
            ax.text(-0.058, 1.50, "Thinning −0.020 (24%)", ha="left", va="center",
                    fontsize=8.1, fontweight="bold", color="#B45309")
            h_f = plt.Line2D([], [], marker="o", color=CHARCOAL, mfc=CHARCOAL, mec=CHARCOAL, ms=5.8, lw=1.5, label="95% CI excludes 0")
            h_o = plt.Line2D([], [], marker="o", color=CHARCOAL, mfc="white", mec=CHARCOAL, mew=1.35, ms=5.8, lw=1.5, label="95% CI spans 0")
            ax.legend(handles=[h_f, h_o], frameon=True, facecolor="white", edgecolor="#CBD5E1",
                      loc="upper left", fontsize=8.4, handletextpad=0.4)

        ax.set_ylim(-0.55, 9.35)
        ax.set_xlabel(xlab, fontsize=9.4)
        ax.set_xlim(*xlim)
        if col_idx == 0:
            # R11: Crisp x10^-3 labels eliminate crowding completely
            ax.set_xticks([-0.003, -0.002, -0.001, 0.0, 0.001, 0.002])
            ax.set_xticklabels(["−3", "−2", "−1", "0", "1", "2"], fontsize=8.8)
        else:
            ax.set_xticks([-0.10, -0.075, -0.05, -0.025, 0.0, 0.025])
            ax.set_xticklabels(["−0.10", "−0.075", "−0.05", "−0.025", "0", "0.025"], fontsize=8.5)
        ax.set_title(title_c, loc="left", pad=8, fontsize=10.2)

    save(fig, "fig3_e2_well_budget_compression")
    print("Saved updated Figure 3 (clean 3b gap arrow + 3c x10^-3 ticks)")


# ==============================================================================
# MAIN FIGURE 4 (R10): HCC Cohort Contrasts including B2 Sensitivity Rows
# ==============================================================================
def make_fig4_hcc() -> None:
    s8_data = pd.read_csv(TABLES / "H1V2_LICOB_DUAL_COMPLETE_S8.tsv", sep="\t")
    b2_data = pd.read_csv(TABLES / "H1V2_B2_MATCHED_ORDER_AUDIT.tsv", sep="\t")
    b2_data = b2_data[b2_data.scope == "paired"].copy()
    DUAL = "H1-v2-Dual-Best"
    ANCHOR = "H1-v2-AnchorOnly-Best"

    fig, axes = plt.subplots(
        1, 4, figsize=(12.7, 6.25),
        gridspec_kw={"wspace": 0.13, "left": 0.335, "right": 0.985, "bottom": 0.115, "top": 0.895},
    )
    groups = (
        ("LIMORE", "LIMORE 2D (50 lines, Q = 60)", 14.3, [
            ("s8", DUAL, "B1", 5, "Dual − B1", NAVY),
            ("s8", DUAL, DUAL, 0, "Dual − matched K = 0", NAVY),
            ("b2", DUAL, "B2-Dual-order", 5, "Dual − B2 (same Dual anchors)*", AMBER),
            ("s8", DUAL, ANCHOR, 5, "Dual − Anchor-only", PURPLE),
        ]),
        ("LICOB", r"LICOB 3D (38 donors, Q = 68; $\lambda_{\mathrm{sel}}$ = 0.12)", 9.2, [
            ("s8", DUAL, "B1", 5, "Dual − B1", NAVY),
            ("s8", DUAL, DUAL, 0, "Dual − matched K = 0", NAVY),
            ("b2", DUAL, "B2-Dual-order", 5, "Dual − B2 (same Dual anchors)*", AMBER),
            ("s8", ANCHOR, "B1", 5, "Anchor-only − B1", TEAL),
            ("s8", DUAL, ANCHOR, 5, "Dual − Anchor-only", PURPLE),
        ]),
        ("LIMORE_to_LICOB", "LIMORE → LICOB (38 donors, Q = 45)", 3.1, [
            ("s8", ANCHOR, "Bsimple", 5, "Anchor-only − B4 (kNN)", TEAL),
            ("s8", ANCHOR, ANCHOR, 0, "Anchor-only − matched K = 0", TEAL),
            ("s8", ANCHOR, "B2", 5, "Anchor-only − B2 (same anchors)", AMBER),
        ]),
    )

    source_rows = []
    metric_specs = (
        ("within_drug_spearman", "Δ Per-drug Spearman ρ", (-0.13, 0.48)),
        ("ndcg_at_5", "Δ NDCG@5", (-0.042, 0.095)),
        ("precision_at_5", "Δ Precision@5", (-0.105, 0.110)),
        ("interaction_spearman", "Δ Interaction ρ", (-0.105, 0.275)),
    )
    for i, (metric, title, limits) in enumerate(metric_specs):
        ax = axes[i]
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E4EBF1", linewidth=0.75)
        ax.axvline(0, color=SLATE, linestyle="--", linewidth=1.0)
        ax.spines["left"].set_visible(False)
        ax.set(xlim=limits, ylim=(-0.45, 14.95), yticks=[])
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=11)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="x", labelsize=9.0)

        for study, heading, y, comparisons in groups:
            ax.axhspan(y - 0.34, y + 0.36, color="#EAF0F5", zorder=0)
            if i == 0:
                ax.text(-0.045, y, heading, transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontweight="bold", fontsize=9.15, color=CHARCOAL)
            for j, (src_kind, model, ref, k, label, color) in enumerate(comparisons):
                at = y - 0.90 - 0.92 * j
                if j % 2 == 1:
                    ax.axhspan(at - 0.44, at + 0.44, color="#F8FAFC", zorder=0)
                df = b2_data if src_kind == "b2" else s8_data
                row, = df[(df.study == study) & (df.candidate == f"{model}/5") &
                          (df.comparator == f"{ref}/{k}") & (df.metric == metric)].to_dict("records")
                val, lo, hi = float(row["delta"]), float(row["lo95"]), float(row["hi95"])
                sig = (lo > 0) or (hi < 0)
                ax.errorbar(val, at, xerr=[[val - lo], [hi - val]], color=color, fmt="o",
                            lw=1.65, markersize=5.6, capsize=2.8, mfc=(color if sig else "white"),
                            mec=color, mew=1.35, zorder=5)
                if i == 0:
                    ax.text(-0.045, at, label, transform=ax.get_yaxis_transform(),
                            ha="right", va="center", fontsize=8.85, color=CHARCOAL)
                source_rows.append({
                    "study": study,
                    "candidate": f"{model}/5",
                    "comparator": f"{ref}/{k}",
                    "metric": metric,
                    "delta": val,
                    "lo95": lo,
                    "hi95": hi,
                    "candidate_value": float(row["candidate_value"]),
                    "reference_value": float(row["reference_value"]),
                    "draws": int(row["draws"]),
                    "independent_groups": int(row["independent_groups"]),
                    "observed_pairs": int(row["observed_pairs"]),
                    "min_q": int(row["min_q"]),
                    "max_q": int(row["max_q"]),
                    "display_contrast": label,
                    "reference_k": 0 if ref == "B1" else k,
                    "source_table": "S14A_posthoc_exact_dual_B2" if src_kind == "b2" else "S8_locked",
                })

    fig.text(0.985, 0.022,
             "Paired 95% CI  •  Filled markers exclude zero  •  *Post-hoc exact-Dual-anchor B2 sensitivity (Table S14)",
             ha="right", color=SLATE, fontsize=8.8)
    pd.DataFrame(source_rows).to_csv(TABLES / "Figure_4_Source_Data.tsv", sep="\t", index=False)
    save(fig, "fig4_hcc_endpoints_and_tkis")
    print(f"Saved updated Figure 4 ({len(source_rows)} rows written to Figure_4_Source_Data.tsv)")


# ==============================================================================
# SUPPLEMENTARY FIGURE S5: Exploratory HCC TKIs (unchanged visual, clean rebuild)
# ==============================================================================
def make_figS5_tki() -> None:
    data = pd.read_csv(TABLES / "H1V2_HCC_TKI_PAIRED_95CI.tsv", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.15), gridspec_kw={"left": 0.268, "right": 0.975, "bottom": 0.15,
                                                                     "top": 0.77, "wspace": 0.22})
    fig.text(0.06, 0.94, "In vitro sensitivity ranking for HCC TKIs", fontweight="bold", fontsize=13)
    fig.text(0.06, 0.875, "Exploratory, unadjusted for multiple testing; clinical outcomes not assessed",
             color=SLATE, fontsize=10)
    source = []
    for ax, contrast, title in zip(axes, ("Dual_K5 - B1", "Dual_K5 - AnchorOnly_K5"),
                                   ("Dual − RNA-only B1", "Dual − Anchor-only")):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E4EBF1", linewidth=0.75)
        ax.axvline(0, color=SLATE, linestyle="--", linewidth=1.0)
        ax.spines["left"].set_visible(False)
        ax.set(xlim=(-0.65, 0.76), ylim=(-0.55, 5.7), yticks=[])
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=12)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel("Paired Δ per-drug Spearman ρ (95% CI)", fontsize=9.6)
        for i, study in enumerate(("LICOB", "LIMORE")):
            color = NAVY if study == "LICOB" else TEAL
            for j, tki in enumerate(("Lenvatinib", "Sorafenib", "Regorafenib")):
                row, = data[(data.study == study) & (data.tki == tki) &
                            (data.arm_or_contrast == contrast)].to_dict("records")
                at = 5.2 - i * 3.05 - j
                if j % 2 == 0:
                    ax.axhspan(at - 0.47, at + 0.47, color="#F3F6F8", zorder=0)
                val, lo, hi = float(row["spearman_rho"]), float(row["lo95"]), float(row["hi95"])
                ax.errorbar(val, at, xerr=[[val - lo], [hi - val]], color=color, fmt="o",
                            lw=1.6, markersize=5.5, capsize=2.8, mfc=(color if lo > 0 or hi < 0 else "white"), zorder=5)
                if ax is axes[0]:
                    ax.text(-0.045, at, f'{study} · {tki} (n = {row["n_eval"]})',
                            transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9, color=color)
                source.append(row)
    pd.DataFrame(source).to_csv(TABLES / "Figure_S5_Source_Data.tsv", sep="\t", index=False)
    save(fig, "figS5_hcc_tki_exploratory")
    print("Saved refreshed Figure S5")


if __name__ == "__main__":
    make_fig1_study_design()
    make_fig2_pancancer()
    make_fig3_compression()
    make_fig4_hcc()
    make_figS5_tki()
