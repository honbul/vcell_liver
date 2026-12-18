#!/usr/bin/env python3
"""
Generate updated Main Figure 3 (A1/A2 readability overhaul) and new Supplementary
Figure S6 (C1 per-drug B1 vs. Dual K=5 Spearman rho scatter + exact source data)
for Paper A v27.

Run on g1 (where /mnt/S1/sdata/workbench/Virtual_Cell/gssong is mounted):
    python3 scripts/make_paper_a_v27_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# ==============================================================================
# Publication styling (matched to make_paper_a_v25_figures.py)
# ==============================================================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.4,
    "axes.labelweight": "bold",
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#334155",
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "legend.fontsize": 8.6,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1B365D"
BLUE = "#2B6CB0"
SKY = "#63B3ED"
CORAL = "#C53030"
TEAL = "#0D9488"
AMBER = "#D97706"
SLATE = "#64748B"
CHARCOAL = "#1E293B"
GRID = "#E2E8F0"
BG_SOFT = "#F8FAFC"

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figures"
TABLES = ROOT / "tables"
H1_BASE = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/nextgen_v2/h1_v2")
H1_SCORE = H1_BASE / "score-a"
E2_SCORE = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h1_e2/e2-score-a")


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(direction="out", length=3.5, width=0.85)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=13.0, fontweight="bold", color="#0F172A", va="bottom", ha="left")


def save(fig: plt.Figure, stem: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{stem}.pdf", format="pdf", dpi=600)
    fig.savefig(FIGS / f"{stem}.png", format="png", dpi=600)
    plt.close(fig)


# ==============================================================================
# MAIN FIGURE 3 (v27: A1 + A2 — code-free schedules, neutral diamond for 16x1,
# explicit categorical 92-well separation, clear Published-anchor vs Reconst.)
# ==============================================================================
def make_fig3_compression() -> None:
    e2m = pd.read_csv(E2_SCORE / "E2_METRICS.tsv", sep="\t")
    post = pd.read_csv(TABLES / "E2_POSTHOC_PAIRED_CONTRASTS.tsv", sep="\t")

    fig = plt.figure(figsize=(9.1, 8.95))
    # Upper row: CTRPv2 curve | categorical equal-92w inset | GDSC2 curve
    gs_ctrp = fig.add_gridspec(2, 1, left=0.086, right=0.402, top=0.862, bottom=0.478, hspace=0.20)
    gs_zoom = fig.add_gridspec(2, 1, left=0.418, right=0.556, top=0.862, bottom=0.478, hspace=0.20)
    gs_gdsc = fig.add_gridspec(2, 1, left=0.652, right=0.985, top=0.862, bottom=0.478, hspace=0.20)
    # Lower row: Paired contrasts (generous left room for explicit baseline labels)
    gs_bot = fig.add_gridspec(1, 2, left=0.388, right=0.985, top=0.358, bottom=0.068, wspace=0.14)

    well_map_ctrp = {
        "Single-dose": 22,
        "Reduced-3pt": 42,
        "Reduced-6pt": 72,
        "Reduced-8pt": 92,
        "Full-curve-1rep": 92,
        "Full-curve": 172,
    }
    well_map_gdsc = {
        "Single-dose": 17,
        "Reduced-3pt": 27,
        "Reduced-6pt": 42,
        "Full-curve": 47,
    }
    # A1: Keep ONLY doses x replicates (no P / F / * / <20% / Ref codes!)
    sched_ctrp = {
        "Single-dose": ("1×2", (-2, 5)),
        "Reduced-3pt": ("3×2", (0, 5)),
        "Reduced-6pt": ("6×2", (-6, 5)),
        "Reduced-8pt": ("8×2 & 16×1\n(92w)", (37, 12)),
        "Full-curve": ("16×2", (-2, 5)),
    }
    sched_gdsc = {
        "Single-dose": ("1×1", (2, 4)),
        "Reduced-3pt": ("3×1", (0, 4)),
        "Reduced-6pt": ("6×1", (-3, 4)),
        "Full-curve": ("7×1", (2, 4)),
    }

    def plot_screen(screen: str, gs_spec, wmap: dict[str, int], n_lin: int, letter: str):
        ax_n = fig.add_subplot(gs_spec[0, 0])
        ax_r = fig.add_subplot(gs_spec[1, 0], sharex=ax_n)
        style_axes(ax_n, "y")
        style_axes(ax_r, "y")

        order = [k for k in wmap.keys() if k != "Full-curve-1rep"]
        r1_store = {"ndcg_at_5": {}, "within_drug_spearman": {}}
        r8_store = {"ndcg_at_5": {}, "within_drug_spearman": {}}
        min_ndcg_lo = 1.0

        for arm, col, mk in [("Dual", NAVY, "o"), ("AnchorOnly", CORAL, "s")]:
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
                ax.errorbar(xs, ys, yerr=[elo, ehi], marker=mk, color=col, lw=1.95, ms=5.8,
                            mec="white", mew=0.6, capsize=2.6, zorder=4)
                if arm == "Dual" and ax is ax_r:
                    sdict = sched_ctrp if screen == "CTRPv2" else sched_gdsc
                    for c, xv, yv, hi_e in zip(order, xs, ys, ehi):
                        txt, (dx, dy) = sdict[c]
                        if screen == "CTRPv2" and c == "Reduced-8pt":
                            ax.annotate(
                                txt, xy=(xv, yv + hi_e), xytext=(dx, dy),
                                textcoords="offset points", ha="center", va="bottom",
                                fontsize=8.0, fontweight="bold", color=NAVY, linespacing=1.05,
                                arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.75, shrinkA=1, shrinkB=2),
                                zorder=6,
                            )
                        else:
                            ax.annotate(
                                txt, xy=(xv, yv + hi_e), xytext=(dx, dy),
                                textcoords="offset points", ha="center", va="bottom",
                                fontsize=8.3, fontweight="bold", color=NAVY, linespacing=1.02, zorder=6,
                            )
                if screen == "CTRPv2":
                    r1 = e2m[(e2m.screen == screen) & (e2m.scope == "primary") & (e2m.level == "study") &
                             (e2m.arm == arm) & (e2m.condition == "Full-curve-1rep") & (e2m.metric == metric)].iloc[0]
                    r1_store[metric][arm] = r1
                    if metric == "ndcg_at_5":
                        min_ndcg_lo = min(min_ndcg_lo, float(r1.lo95))
                    # A2: Neutral diamond marker (D) in matching arm color instead of star (*)
                    ax.scatter([92], [r1.value], marker="D", s=46, facecolor=col,
                               edgecolor="white", lw=0.8, zorder=7)

        b1_vals, pub_vals = {}, {}
        for ax, metric in [(ax_n, "ndcg_at_5"), (ax_r, "within_drug_spearman")]:
            b1 = e2m[(e2m.screen == screen) & (e2m.scope == "primary") & (e2m.level == "study") &
                     (e2m.condition == "B1") & (e2m.metric == metric)].iloc[0].value
            pub = e2m[(e2m.screen == screen) & (e2m.scope == "primary") & (e2m.level == "study") &
                      (e2m.arm == "Dual") & (e2m.condition == "Published-anchor") & (e2m.metric == metric)].iloc[0].value
            b1_vals[metric] = b1
            pub_vals[metric] = pub
            ax.axhline(b1, ls="--", color=SLATE, lw=1.25, zorder=2)
            ax.axhline(pub, ls=":", color=NAVY, lw=1.40, alpha=0.85, zorder=2)
            if screen == "CTRPv2":
                ax.axvspan(0, 96, color=TEAL, alpha=0.05, zorder=0)
                ax.axvline(96, ls="-.", color=TEAL, lw=1.25, alpha=0.9, zorder=2)
            else:
                ax.axvspan(13.5, 51.5, color=TEAL, alpha=0.05, zorder=0)

        ax_n.set_title(f"{screen} raw curves (n = {n_lin})", loc="left", pad=7, fontsize=10.2)
        panel_label(ax_n, letter, x=(-0.22 if screen == "CTRPv2" else -0.21), y=1.09)
        ax_n.set_ylabel("NDCG@5 (marginal CI)", fontsize=9.3)
        ax_r.set_ylabel("Per-drug ρ (marginal CI)", fontsize=9.3)
        ax_r.set_xlabel("Incremental wells / sample\n(5 anchors + 12 controls)", fontsize=8.9, labelpad=4)
        plt.setp(ax_n.get_xticklabels(), visible=False)

        if screen == "CTRPv2":
            y_lo = min(0.9315, min_ndcg_lo - 0.0018)
            ax_n.set_ylim(y_lo, 0.9665)
            ax_n.text(100, y_lo + 0.0012, "Single 96-well\nplate limit", color=TEAL,
                      fontsize=8.2, va="bottom", fontweight="bold")
            ax_r.set_ylim(0.390, 0.725)
            ax_n.set_xlim(10, 186)

            # A2: Explicit categorical separation of the two 92-well schedules (8x2 vs 16x1)
            ax_zn = fig.add_subplot(gs_zoom[0, 0], sharey=ax_n)
            ax_zr = fig.add_subplot(gs_zoom[1, 0], sharey=ax_r)
            xs_cat = [0.18, 0.42, 0.72, 0.96]
            for ax_z, metric in [(ax_zn, "ndcg_at_5"), (ax_zr, "within_drug_spearman")]:
                style_axes(ax_z, "y")
                ax_z.set_facecolor("#F6FBF9")
                for sp in ax_z.spines.values():
                    sp.set_visible(True)
                    sp.set_color(NAVY)
                    sp.set_linewidth(0.85)
                ax_z.axhline(b1_vals[metric], ls="--", color=SLATE, lw=1.1, zorder=1)
                ax_z.axhline(pub_vals[metric], ls=":", color=NAVY, lw=1.2, alpha=0.8, zorder=1)
                ax_z.axvline(0.57, color="#94A3B8", lw=0.85, ls=":", zorder=1)

                d8 = r8_store[metric]["Dual"]; d1 = r1_store[metric]["Dual"]
                a8 = r8_store[metric]["AnchorOnly"]; a1 = r1_store[metric]["AnchorOnly"]
                ax_z.errorbar([xs_cat[0]], [d8.value], yerr=[[d8.value - d8.lo95], [d8.hi95 - d8.value]],
                              fmt="o", color=NAVY, ms=5.5, mec="white", mew=0.55, lw=1.5, capsize=2.3, zorder=4)
                ax_z.errorbar([xs_cat[1]], [d1.value], yerr=[[d1.value - d1.lo95], [d1.hi95 - d1.value]],
                              fmt="D", color=NAVY, ms=5.4, mec="white", mew=0.60, lw=1.5, capsize=2.3, zorder=5)
                ax_z.errorbar([xs_cat[2]], [a8.value], yerr=[[a8.value - a8.lo95], [a8.hi95 - a8.value]],
                              fmt="s", color=CORAL, ms=5.2, mec="white", mew=0.55, lw=1.5, capsize=2.3, zorder=4)
                ax_z.errorbar([xs_cat[3]], [a1.value], yerr=[[a1.value - a1.lo95], [a1.hi95 - a1.value]],
                              fmt="D", color=CORAL, ms=5.4, mec="white", mew=0.60, lw=1.5, capsize=2.3, zorder=5)
                ax_z.set_xlim(0.02, 1.12)
                ax_z.tick_params(axis="y", left=False, labelleft=False)
                ax_z.set_xticks(xs_cat)
                ax_z.tick_params(axis="x", length=0, pad=3)

            ax_zn.set_xticklabels([])
            ax_zn.set_title("Equal 92-well\n(categorical)", fontsize=8.4, fontweight="bold",
                            color=NAVY, pad=5, linespacing=1.08)
            # Clear arm headers at top of NDCG zoom panel (well clear of upper CI caps)
            ax_zn.text(0.30, 0.9652, "Dual", ha="center", va="top", fontsize=7.9, fontweight="bold", color=NAVY)
            ax_zn.text(0.84, 0.9652, "Anch.", ha="center", va="top", fontsize=7.9, fontweight="bold", color=CORAL)
            ax_zr.set_xticklabels(["8×2", "16×1", "8×2", "16×1"], fontsize=7.2, fontweight="bold", rotation=35, ha="right")
            ax_zr.set_xlabel("Both = 92 wells", fontsize=8.4, color=NAVY, labelpad=3)
        else:
            y_lo = min(0.9370, min_ndcg_lo - 0.0028)
            ax_n.set_ylim(y_lo, 0.9552)
            ax_n.text(14.8, y_lo + 0.0007, "All schedules ≤ 1 plate (47w ref)",
                      color="#065F46", fontsize=8.3, va="bottom", fontweight="bold")
            ax_r.set_ylim(0.165, 0.625)
            ax_n.set_xlim(13.5, 51.5)
            # Vertical double-headed gap indicator between Dual Reconst. Full (0.3896) and Dual Published (0.4533)
            full_r = float(e2m[(e2m.screen == "GDSC2") & (e2m.scope == "primary") & (e2m.level == "study") &
                               (e2m.arm == "Dual") & (e2m.condition == "Full-curve") & (e2m.metric == "within_drug_spearman")].value.iloc[0])
            ax_r.plot([31.2, 47.0], [full_r, full_r], ls=":", color=CORAL, lw=0.95, alpha=0.85, zorder=2)
            ax_r.annotate("", xy=(33.0, pub_vals["within_drug_spearman"]), xytext=(33.0, full_r),
                          arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.25), zorder=5)
            ax_r.annotate("Reconst. gap:\n−0.064 (76.2%)", xy=(33.0, 0.456), xytext=(24.4, 0.556),
                          ha="center", va="center", fontsize=8.2, fontweight="bold", color=NAVY,
                          bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=NAVY, lw=0.7),
                          arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0, connectionstyle="arc3,rad=-0.12"))

    plot_screen("CTRPv2", gs_ctrp, well_map_ctrp, 271, "a")
    plot_screen("GDSC2", gs_gdsc, well_map_gdsc, 679, "b")

    # Clean unified top legend (no status-code key; explicitly defines diamond marker & doses x replicates)
    h_dual = Line2D([], [], marker="o", color=NAVY, mfc=NAVY, mec="white", mew=0.6, ms=6.2, lw=1.95,
                    label="Dual (RNA + K = 5)")
    h_anch = Line2D([], [], marker="s", color=CORAL, mfc=CORAL, mec="white", mew=0.6, ms=6.0, lw=1.95,
                    label="Anchor-only (K = 5)")
    h_16x1 = Line2D([], [], marker="D", color="none", mfc=CHARCOAL, mec="white", mew=0.7, ms=6.0,
                    label="16×1 (92w; colored by arm)")
    h_b1 = Line2D([], [], ls="--", color=SLATE, lw=1.35, label="RNA-only B1 (0w)")
    h_pub = Line2D([], [], ls=":", color=NAVY, lw=1.45, alpha=0.85, label="Dual Published-anchor")

    fig.legend(
        handles=[h_dual, h_anch, h_16x1, h_b1, h_pub],
        loc="upper center", bbox_to_anchor=(0.535, 0.996),
        ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=8.5, columnspacing=1.25, handletextpad=0.45, borderpad=0.42,
    )
    fig.text(0.535, 0.922, "Point labels show doses × replicates (design-criteria outcomes and Δρ CI status in Table 2)",
             ha="center", va="center", fontsize=8.45, color="#475569", style="italic")

    # Lower panels (c, d): explicit contrast targets — never collapse Published-anchor vs Reconst. Full
    contrasts = [
        ("equal_92_well", "CTRPv2", "Dual/Full-curve-1rep", "Dual/Reduced-8pt", "CTRPv2 Dual: 16×1 − 8×2"),
        ("equal_92_well", "CTRPv2", "AnchorOnly/Full-curve-1rep", "AnchorOnly/Reduced-8pt", "CTRPv2 Anchor-only: 16×1 − 8×2"),
        ("vs_published_anchor", "CTRPv2", "Dual/Full-curve", "Dual/Published-anchor", "CTRPv2 Dual: Reconst. Full (172w) − Published"),
        ("vs_published_anchor", "CTRPv2", "Dual/Reduced-8pt", "Dual/Published-anchor", "CTRPv2 Dual: 8×2 (92w) − Published"),
        ("vs_published_anchor", "CTRPv2", "Dual/Single-dose", "Dual/Published-anchor", "CTRPv2 Dual: 1×2 (22w) − Published"),
        ("vs_published_anchor", "GDSC2", "Dual/Full-curve", "Dual/Published-anchor", "GDSC2 Dual: Reconst. Full (47w) − Published"),
        ("vs_published_anchor", "GDSC2", "Dual/Reduced-3pt", "Dual/Published-anchor", "GDSC2 Dual: 3×1 (27w) − Published"),
        ("vs_published_anchor", "GDSC2", "Dual/Single-dose", "Dual/Published-anchor", "GDSC2 Dual: 1×1 (17w) − Published"),
    ]
    y_coords = [8.2, 7.2, 5.5, 4.5, 3.5, 2.0, 1.0, 0.0]

    for col_idx, (metric, xlab, title_c, letter, xlim) in enumerate([
        ("ndcg_at_5", "Paired ΔNDCG@5 (×10⁻³) [95% CI]", "Paired ranking (ΔNDCG@5)", "c", (-0.0038, 0.0030)),
        ("within_drug_spearman", "Paired Δ per-drug ρ [95% CI]", "Paired stratification (Δρ)", "d", (-0.114, 0.042)),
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
                        ms=6.0, lw=1.8, capsize=2.7, zorder=4)

        if col_idx == 0:
            ax.text(xlim[0] - 0.0002, 8.82, "Equal 92-well budget", fontsize=8.7,
                    fontweight="bold", color="#065F46", ha="right", va="bottom", clip_on=False)
            ax.text(xlim[0] - 0.0002, 6.08, "Subsampled vs. Published-anchor", fontsize=8.7,
                    fontweight="bold", color=NAVY, ha="right", va="bottom", clip_on=False)
            ax.set_yticks(y_coords)
            ax.set_yticklabels([c[4] for c in contrasts], fontsize=8.6)
            panel_label(ax, letter, x=-1.18, y=1.06)
        else:
            ax.set_yticks(y_coords)
            ax.set_yticklabels([])
            panel_label(ax, letter, x=-0.06, y=1.06)
            ax.annotate("", xy=(-0.0637, 2.52), xytext=(0.0, 2.52),
                        arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.3))
            ax.text(-0.0318, 2.63, "Reconst. −0.064 (76.2%)", ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color=CORAL)
            ax.annotate("", xy=(-0.0836, 1.50), xytext=(-0.0637, 1.50),
                        arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.3))
            ax.text(-0.061, 1.50, "Thinning −0.020 (23.8%)", ha="left", va="center",
                    fontsize=7.7, fontweight="bold", color="#B45309")
            h_f = Line2D([], [], marker="o", color=CHARCOAL, mfc=CHARCOAL, mec=CHARCOAL, ms=5.6, lw=1.5, label="95% CI excludes 0")
            h_o = Line2D([], [], marker="o", color=CHARCOAL, mfc="white", mec=CHARCOAL, mew=1.35, ms=5.6, lw=1.5, label="95% CI spans 0")
            ax.legend(handles=[h_f, h_o], frameon=True, facecolor="white", edgecolor="#CBD5E1",
                      loc="upper left", fontsize=8.2, handletextpad=0.4)

        ax.set_ylim(-0.55, 9.35)
        ax.set_xlabel(xlab, fontsize=9.2)
        ax.set_xlim(*xlim)
        if col_idx == 0:
            ax.set_xticks([-0.003, -0.002, -0.001, 0.0, 0.001, 0.002])
            ax.set_xticklabels(["−3", "−2", "−1", "0", "1", "2"], fontsize=8.7)
        else:
            ax.set_xticks([-0.10, -0.075, -0.05, -0.025, 0.0, 0.025])
            ax.set_xticklabels(["−0.10", "−0.075", "−0.05", "−0.025", "0", "0.025"], fontsize=8.3)
        ax.set_title(title_c, loc="left", pad=8, fontsize=9.8)

    save(fig, "fig3_e2_well_budget_compression")
    print("Saved updated Figure 3 (v27: A1/A2 clean schedules + neutral diamond + categorical 92w split)")


# ==============================================================================
# SUPPLEMENTARY FIGURE S6 (C1): Per-drug B1 vs. Dual (K = 5) Spearman rho
# Computed directly from frozen primary-a/*.npz + registered labels using
# official H1-v2 scoring rules (exact <= 4e-10 parity with H1V2_METRICS.tsv).
# ==============================================================================
def make_figS6_per_drug_b1_vs_dual() -> None:
    code_src = H1_BASE / "code-c82c528/src"
    if str(code_src) not in sys.path:
        sys.path.insert(0, str(code_src))

    from nextgen_h1_anchor import metrics as h1_metrics
    from vc_build import v0plus_score
    from nextgen_h1_v2.data import STUDY

    metrics_df = pd.read_csv(H1_SCORE / "H1V2_METRICS.tsv", sep="\t")
    all_rows = []

    for study in ("CTRPv2", "GDSC2", "PRISM20Q2"):
        chem = pd.read_csv(STUDY / study / "chemistry.tsv", sep="\t", index_col=0).fillna("")
        fold_means_b1, fold_means_dual = [], []
        per_drug: dict[int, dict[int, tuple[int, float, float]]] = {}

        for fold in range(3):
            task = f"{study}-{fold}"
            lbl = np.load(STUDY / "labels" / f"{task}.npz", allow_pickle=False)
            pred = np.load(H1_BASE / f"primary-a/{task}.npz", allow_pickle=False)
            idx, q = pred["index"], pred["q"]
            y_q = lbl["y"][idx][:, q]
            have = np.isfinite(y_q)
            r_y = h1_metrics.ranks(y_q[None, ...], 1)
            r_b1 = h1_metrics.ranks(np.where(have, pred["B1/0"], np.nan)[None, ...], 1)
            r_du = h1_metrics.ranks(np.where(have, pred["H1-v2-Dual-Best/5"], np.nan)[None, ...], 1)
            c_b1 = v0plus_score.correlations(r_y, r_b1)[0]
            c_du = v0plus_score.correlations(r_y, r_du)[0]
            fold_means_b1.append(float(np.nanmean(c_b1)))
            fold_means_dual.append(float(np.nanmean(c_du)))
            for j, d_idx in enumerate(q):
                d_idx = int(d_idx)
                n_obs = int(have[:, j].sum())
                if np.isfinite(c_b1[j]) and np.isfinite(c_du[j]):
                    per_drug.setdefault(d_idx, {})[fold] = (n_obs, float(c_b1[j]), float(c_du[j]))

        # Exact machine-precision assertion against official H1V2_METRICS.tsv
        off_b1 = float(metrics_df[(metrics_df.study == study) & (metrics_df.panel == "Q8") &
                                  (metrics_df.arm == "B1") & (metrics_df.k == 0) &
                                  (metrics_df.metric == "within_drug_spearman")].value.iloc[0])
        off_du = float(metrics_df[(metrics_df.study == study) & (metrics_df.panel == "Q8") &
                                  (metrics_df.arm == "H1-v2-Dual-Best") & (metrics_df.k == 5) &
                                  (metrics_df.metric == "within_drug_spearman")].value.iloc[0])
        assert abs(off_b1 - np.mean(fold_means_b1)) < 1e-9, (study, "B1", off_b1, np.mean(fold_means_b1))
        assert abs(off_du - np.mean(fold_means_dual)) < 1e-9, (study, "Dual", off_du, np.mean(fold_means_dual))

        for d_idx, fmap in sorted(per_drug.items()):
            folds = sorted(fmap.keys())
            b1_vals = [fmap[f][1] for f in folds]
            du_vals = [fmap[f][2] for f in folds]
            b1_mean = float(np.mean(b1_vals))
            du_mean = float(np.mean(du_vals))
            row = {
                "dataset": study,
                "drug_id": str(chem.index[d_idx]),
                "drug_name": str(chem.iloc[d_idx]["source_compound_label"]),
                "source_target_labels": str(chem.iloc[d_idx]["drug_target_source_labels"]),
                "b1_spearman_rho": b1_mean,
                "dual_k5_spearman_rho": du_mean,
                "delta_rho": du_mean - b1_mean,
                "n_eval_observations": int(sum(fmap[f][0] for f in folds)),
                "n_contributing_folds": len(folds),
                "contributing_folds": ",".join(str(f) for f in folds),
            }
            for f in range(3):
                if f in fmap:
                    row[f"fold{f}_n_obs"] = fmap[f][0]
                    row[f"fold{f}_b1_rho"] = fmap[f][1]
                    row[f"fold{f}_dual_rho"] = fmap[f][2]
                else:
                    row[f"fold{f}_n_obs"] = 0
                    row[f"fold{f}_b1_rho"] = np.nan
                    row[f"fold{f}_dual_rho"] = np.nan
            all_rows.append(row)

    df = pd.DataFrame(all_rows)
    out_tsv = TABLES / "Figure_S6_Per_Drug_B1_vs_Dual.tsv"
    df.to_csv(out_tsv, sep="\t", index=False)
    print(f"Saved {out_tsv} ({len(df)} drug-screen rows; verified <=1e-9 vs H1V2_METRICS.tsv)")

    # Plot 3-facet square scatter (CTRPv2 / GDSC2 / PRISM20Q2)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.072, right=0.988, top=0.81, bottom=0.17, wspace=0.11)

    lo, hi = -0.15, 0.90
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8]

    for idx_s, (ax, study, letter) in enumerate(zip(axes, ("CTRPv2", "GDSC2", "PRISM20Q2"), ("a", "b", "c"))):
        sub = df[df.dataset == study].copy()
        style_axes(ax, "both")
        ax.grid(axis="both", color=GRID, linewidth=0.6, zorder=0)

        # Diagonal y = x reference line and light shading above y = x
        ax.fill_between([lo, hi], [lo, hi], [hi, hi], color="#EFF6FF", alpha=0.45, zorder=0)
        ax.plot([lo, hi], [lo, hi], ls="--", color=SLATE, lw=1.2, zorder=2)

        sub3 = sub[sub.n_contributing_folds == 3]
        sub12 = sub[sub.n_contributing_folds < 3]

        ax.scatter(sub3.b1_spearman_rho, sub3.dual_k5_spearman_rho,
                   s=28, facecolor=NAVY, edgecolor="white", lw=0.55, alpha=0.88, zorder=4)
        ax.scatter(sub12.b1_spearman_rho, sub12.dual_k5_spearman_rho,
                   s=30, facecolor="white", edgecolor=BLUE, lw=1.25, alpha=0.95, zorder=5)

        # Highlight any drug below y = x (transparent exception callout, clear of bottom-right box)
        below = sub[sub.delta_rho < 0]
        for _, r in below.iterrows():
            ax.scatter([r.b1_spearman_rho], [r.dual_k5_spearman_rho],
                       s=38, facecolor=CORAL, edgecolor="white", lw=0.7, zorder=6)
            ax.annotate(
                f"{r.drug_name}\n(Δ = {r.delta_rho:+.3f})",
                xy=(r.b1_spearman_rho, r.dual_k5_spearman_rho),
                xytext=(0.71, 0.34),
                ha="center", va="center", fontsize=7.5, fontweight="bold", color=CORAL,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEF2F2", edgecolor=CORAL, lw=0.65),
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.95, shrinkB=4),
                zorder=7,
            )

        n_tot = len(sub)
        n_pos = int((sub.delta_rho > 0).sum())
        med = float(sub.delta_rho.median())
        q25, q75 = float(sub.delta_rho.quantile(0.25)), float(sub.delta_rho.quantile(0.75))

        # Place summary box in completely empty bottom-right triangle below y = x (zero point overlap!)
        ax.text(
            0.96, 0.04,
            f"Dual > B1: {n_pos}/{n_tot}\nMedian Δρ: {med:+.3f}\nIQR: [{q25:+.3f}, {q75:+.3f}]",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.7, color=CHARCOAL,
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CBD5E1", lw=0.75, alpha=0.95),
            zorder=7,
        )
        ax.text(0.84, 0.77, "y = x", transform=ax.transAxes, fontsize=7.8, color=SLATE,
                rotation=45, ha="center", va="center", fontweight="bold")

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_title(f"{study} ({n_tot} query drugs)", loc="left", pad=6, fontsize=9.8)
        panel_label(ax, letter, x=(-0.16 if idx_s == 0 else -0.08), y=1.06)
        if idx_s == 0:
            ax.set_ylabel("Dual (K = 5) per-drug Spearman ρ", fontsize=9.2)
        if idx_s == 1:
            ax.set_xlabel("RNA-only B1 per-drug Spearman ρ", fontsize=9.2, labelpad=6)

    h_f3 = Line2D([], [], marker="o", color="none", mfc=NAVY, mec="white", mew=0.6, ms=6.2,
                  label="All 3 outer folds")
    h_f12 = Line2D([], [], marker="o", color="none", mfc="white", mec=BLUE, mew=1.25, ms=6.0,
                   label="1–2 outer folds (anchor pool in remaining fold)")
    h_bel = Line2D([], [], marker="o", color="none", mfc=CORAL, mec="white", mew=0.6, ms=6.2,
                   label="Dual < B1 (1/200 drug–screen evaluations)")
    fig.legend(handles=[h_f3, h_f12, h_bel], loc="upper center", bbox_to_anchor=(0.53, 0.99),
               ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
               fontsize=8.1, columnspacing=1.1, handletextpad=0.4)

    save(fig, "figS6_per_drug_b1_vs_dual")
    print("Saved new Supplementary Figure S6 (C1 per-drug B1 vs. Dual K = 5 scatter)")


if __name__ == "__main__":
    make_fig3_compression()
    make_figS6_per_drug_b1_vs_dual()
