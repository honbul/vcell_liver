#!/usr/bin/env python3
"""Generate Paper B v14 publication figures into figures_v14/.

Changes from v10/v12 -> v14 (strictly reading frozen archived & rebuttal TSVs; zero model refits):
- fig1_study_design.png: copied verbatim from figures_v13/fig1_study_design.png.
- fig2_factorial_decomposition.{pdf,png}: copied verbatim from figures_v10/.
- fig3_hierarchy_gdsc1_stability.{pdf,png}: replace literal 'τf_s' underscores with
  Matplotlib mathtext subscripts ($\\tau f_s$) across panels a and b.
- fig4_nonlinear_comparison.{pdf,png}: replace literal 'τf_s' underscore with
  Matplotlib mathtext subscript ($\\tau f_s$) in panel a.
- fig5_generalization_boundaries.{pdf,png}: unify panel b LINCS-observed per-drug rho
  bar labels to 3 decimal places computed directly from raw archived values (no '+'
  prefix on positive absolute correlations; proper minus sign on negative values;
  raw 0.134989... -> 0.135, never 0.14).
- figS1_tau_sensitivity.{pdf,png}: replace literal 'τf_s' underscores with Matplotlib
  mathtext subscripts ($\\tau f_s$) and render matrix formula cleanly.
- figS2_held68_evaluator_audit.{pdf,png}: replace internal code box header '(EXP-04)'
  with descriptive 'Multi-component objective-repair sensitivity'.
- figS3_methodological_audits.{pdf,png}: replace internal audit codes (A2, A3, W1,
  EXP-03, W3, T1/0-2, C1-C3) in panel titles and labels with descriptive reader-facing
  titles while preserving v12's revised/legacy CI-width x-axis and 12/12 retention note.
"""
from __future__ import annotations

import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.95,
    "axes.edgecolor": "#2B2D42",
    "xtick.color": "#2B2D42",
    "ytick.color": "#2B2D42",
    "text.color": "#1F2937",
    "mathtext.default": "regular",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Unified semantic palette across all metric-colored panels:
NAVY = "#1B365D"
BLUE = "#2B4C7E"
CORAL = "#D94336"
TEAL = "#00897B"
CYAN = "#2A9D8F"
SKY = "#3B82F6"
AMBER = "#D97706"
VIOLET = "#6C5B7B"
SLATE = "#64748B"
GRID = "#E5E7EB"
CHARCOAL = "#1F2937"

BASE = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/paper_b_h2_posthoc")
TABLES = BASE / "tables"
REBUTTAL_TABLES = BASE / "tables/rebuttal_v6"
REBUTTAL_RUN = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261126/paper_b_v5_rebuttal")
E1_DIR = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e1e3/e1-score")
E3_DIR = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e1e3/e3-score")
E5_SCORE = Path("/mnt/S1/sdata/workbench/Virtual_Cell/gssong/followup_20261124/h2_e5_upgrade/score")
OUT_DIR = BASE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)


def panel_label(ax: plt.Axes, letter: str, x: float = -0.15, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12.2, fontweight="bold",
            color=CHARCOAL, va="bottom", ha="left")


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def fmt_rho3(val: float) -> str:
    """Format absolute Spearman rho to 3 decimal places from raw float (no '+' on positive)."""
    rounded = round(val, 3)
    if abs(rounded) < 1e-12:
        return "0.000"
    if rounded < 0:
        return f"\u2212{abs(rounded):.3f}"
    return f"{rounded:.3f}"


def copy_unchanged_figures() -> None:
    shutil.copy2(BASE / "_archive/figures/figures_v13/fig1_study_design.png", OUT_DIR / "fig1_study_design.png")
    for ext in ("pdf", "png"):
        shutil.copy2(
            BASE / f"_archive/figures/figures_v10/fig2_factorial_decomposition.{ext}",
            OUT_DIR / f"fig2_factorial_decomposition.{ext}",
        )


# ---------------------------------------------------------------------------
# Main Figure 3: Hierarchy across Inference, GDSC1 Models/Support, & Folds
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    e1_m = pd.read_csv(TABLES / "E1_E4_E5_METRICS.tsv", sep="\t")
    e1_ci = pd.read_csv(TABLES / "E1_E4_E5_PAIRED_95CI.tsv", sep="\t")
    e5_m = pd.read_csv(TABLES / "E5_FAMILY980_METRICS.tsv", sep="\t")
    sf = pd.read_csv(TABLES / "E5_SCREEN_FOLD_NDCG_DIAGNOSTIC.tsv", sep="\t")

    fig = plt.figure(figsize=(11.4, 8.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.10, 1.05], width_ratios=[1.05, 1.15],
                          hspace=0.45, wspace=0.46)

    # ===== Panel a: Internal DRP LINCS-observed (724 drugs) by inference setting =====
    ax_a = fig.add_subplot(gs[0, 0])
    panel_label(ax_a, "a", x=-0.34, y=1.10)
    style_axes(ax_a, "x")

    drp_obs = e1_m[(e1_m.cohort == "DRP") & (e1_m.support == "lincs_observed") & (e1_m.screen == "macro")]
    e5_drp_obs = e5_m[(e5_m.cohort == "DRP") & (e5_m.support == "lincs_observed") & (e5_m.screen == "macro")]

    def get_v(df, arm, met):
        return float(df[(df.arm == arm) & (df.metric == met)]["value"].iloc[0])

    shared_arms = [
        ("C1", "ChemTarget (+Int)*"),
        ("H2-v1", "Pooled-Base"),
        ("H2-LOSO-Full", "LOSO-Pooled"),
        ("P3B-Shared", "Hier-MTK (Shared)"),
        ("H2-v2", "Pooled-Tuned"),
    ]
    known_arms = [
        ("C3", "Perm-LINCS"),
        ("C2", "Avail-Mask"),
        ("H2-v3-Combined", r"Hier-MTK ($+\tau f_s$)"),
    ]
    y_sh = np.arange(len(shared_arms), dtype=float)
    y_kn = np.arange(len(known_arms), dtype=float) + len(shared_arms) + 1.15
    y_all = np.concatenate([y_sh, y_kn])
    order = shared_arms + known_arms

    rho_vals = [get_v(e5_drp_obs, a, "spearman") if a in ("C2", "C3") else get_v(drp_obs, a, "spearman") for a, _ in order]
    int_vals = [get_v(e5_drp_obs, a, "interaction_spearman") if a in ("C2", "C3") else get_v(drp_obs, a, "interaction_spearman") for a, _ in order]

    div_y = len(shared_arms) + 0.30
    ax_a.axhspan(div_y, y_kn[-1] + 1.15, color="#EFF6FF", alpha=0.68, zorder=0)
    ax_a.axhline(div_y, color=NAVY, ls="--", lw=1.0, zorder=2)

    h = 0.36
    ax_a.barh(y_all + h / 2, rho_vals, h, color=TEAL, label="Within-drug ρ (724 obs)", zorder=3)
    ax_a.barh(y_all - h / 2, int_vals, h, color=AMBER, label="Interaction ρ (724 obs)", zorder=3)

    for yi, rv, iv in zip(y_all, rho_vals, int_vals):
        ax_a.text(rv + 0.006, yi + h / 2, f"{rv:.3f}", va="center", fontsize=6.9, color=TEAL, fontweight="bold")
        ax_a.text(iv + 0.006, yi - h / 2, f"{iv:.3f}", va="center", fontsize=6.8, color=AMBER, fontweight="bold")

    ax_a.text(0.552, div_y - 0.14, r"Shared / pooled ($\tau f_s = 0$)", ha="right", va="top",
              fontsize=6.9, fontweight="bold", color=SLATE)
    ax_a.text(0.552, y_kn[-1] + 1.00, r"Known-screen ($+\tau f_s$)", ha="right", va="top",
              fontsize=7.0, fontweight="bold", color=NAVY)
    ax_a.text(0.556, -1.04, "*Identical ρ for ChemTarget & +Int | 462 unobs → ρ=0.243",
              ha="right", va="bottom", fontsize=6.0, color=SLATE,
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=GRID, lw=0.6))

    ax_a.set_yticks(y_all)
    ax_a.set_yticklabels([lbl for _, lbl in order], fontsize=7.5)
    ax_a.set_ylim(-1.22, y_kn[-1] + 1.15)
    ax_a.set_xlim(0.0, 0.568)
    ax_a.set_xlabel("DRP macro Spearman correlation (724 LINCS-obs)")
    ax_a.set_title("Internal DRP personalization by inference setting", pad=22, fontsize=9.2)
    ax_a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=7.3)

    # ===== Panel b: GDSC1 All-Drug NDCG@5 model comparison =====
    ax_b = fig.add_subplot(gs[0, 1])
    panel_label(ax_b, "b", x=-0.34, y=1.10)
    style_axes(ax_b, "x")

    gdsc_m = e1_m[(e1_m.cohort == "GDSC1") & (e1_m.support == "all") & (e1_m.screen == "macro") &
                  (e1_m.metric == "ndcg_at_5")]
    gdsc_ci = e1_ci[(e1_ci.cohort == "GDSC1") & (e1_ci.support == "all") & (e1_ci.screen == "macro") &
                    (e1_ci.metric == "ndcg_at_5")]
    cchem_abs = float(gdsc_m[gdsc_m.arm == "Cchem-int"]["value"].iloc[0])

    specs_b = [
        ("H2-v1", "Pooled-Base", SLATE, "o"),
        ("H2-v2", "Pooled-Tuned", CORAL, "o"),
        ("H2-LOSO-Full", "LOSO-Pooled", SKY, "o"),
        ("P3B-Shared", "Hier-MTK (Shared)\n[pooled-CV int.]", CYAN, "o"),
        ("H2-v3-Combined", "Hier-MTK (selected)\n[LOSO int.]", NAVY, "D"),
        ("P1-Minimax", "Minimax-Base*", VIOLET, "s"),
    ]
    yb = np.arange(len(specs_b), dtype=float)
    ax_b.axvline(0.0, color=AMBER, ls="--", lw=1.2, zorder=2)
    ax_b.axvspan(-0.18, 0.0, color="#FEF2F2", alpha=0.40, zorder=0)

    lbl_halo = dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=0.88)
    for yi, (arm, _, col, mk) in zip(yb, specs_b):
        abs_v = float(gdsc_m[gdsc_m.arm == arm]["value"].iloc[0])
        r = gdsc_ci[gdsc_ci.contrast == f"{arm} - Cchem-int"].iloc[0]
        d, lo, hi = float(r["delta"]), float(r["lo95"]), float(r["hi95"])
        ms = 6.5 if arm == "H2-v3-Combined" else 5.6
        ax_b.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt=mk, color=col,
                      ecolor=col, elinewidth=1.8, capsize=3.2, markersize=ms, zorder=4)
        if arm == "H2-LOSO-Full":
            ax_b.text(lo - 0.008, yi, f"{d:+.3f} ({abs_v:.3f})", va="center", ha="right",
                      fontsize=6.9, color=col, bbox=lbl_halo, zorder=5)
        elif arm == "H2-v2":
            ax_b.text(hi + 0.006, yi, f"{d:+.3f} ({abs_v:.3f})", va="center", ha="left",
                      fontsize=6.8, fontweight="bold", color=col, bbox=lbl_halo, zorder=5)
        else:
            ax_b.text(hi + 0.008, yi, f"{d:+.3f} ({abs_v:.3f})", va="center", ha="left",
                      fontsize=6.9, fontweight="bold" if arm == "H2-v3-Combined" else "normal",
                      color=col, bbox=lbl_halo, zorder=5)

    ax_b.text(0.008, 5.50,
              rf"ChemTarget+Int = {cchem_abs:.3f} (all shared inference, $\tau f_s = 0$)",
              fontsize=6.6, fontweight="bold", color=AMBER, ha="left", va="bottom", bbox=lbl_halo, zorder=5)
    ax_b.text(0.02, 0.025,
              "*Minimax-Base leads GDSC1 NDCG (0.639); Hier-MTK selected for multi-endpoint balance",
              transform=ax_b.transAxes, fontsize=6.1, color=SLATE, va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=GRID, lw=0.7))

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([s[1] for s in specs_b], fontsize=7.2)
    ax_b.set_xlim(-0.178, 0.242)
    ax_b.set_ylim(-1.12, 6.02)
    ax_b.set_xlabel("Paired ΔNDCG@5 vs. ChemTarget+Int [95% cond. CI] (abs.)")
    ax_b.set_title("GDSC1 cross-platform model comparison (66 novel scaffolds)", pad=22, fontsize=9.2)

    # ===== Panel c: GDSC1 4 primary metrics & support-conditional split =====
    ax_c = fig.add_subplot(gs[1, 0])
    panel_label(ax_c, "c", x=-0.34, y=1.10)
    style_axes(ax_c, "x")

    gci = e1_ci[(e1_ci.cohort == "GDSC1") & (e1_ci.screen == "macro") &
                (e1_ci.contrast == "H2-v3-Combined - Cchem-int")]

    def get_ci(sup, met):
        r = gci[(gci.support == sup) & (gci.metric == met)].iloc[0]
        return float(r["delta"]), float(r["lo95"]), float(r["hi95"])

    specs_c = [
        ("All (66): NDCG@5", "all", "ndcg_at_5", NAVY),
        ("All (66): Precision@5", "all", "precision_at_5", SKY),
        ("Obs (48): Within-drug ρ", "lincs_observed", "spearman", TEAL),
        ("Obs (48): Interaction ρ", "lincs_observed", "interaction_spearman", AMBER),
        ("Obs (48): NDCG@5", "lincs_observed", "ndcg_at_5", NAVY),
        ("Unobs (18): NDCG@5", "lincs_unobserved", "ndcg_at_5", CORAL),
    ]
    yc = np.array([5.4, 4.4, 3.4, 2.4, 1.0, 0.0])
    ax_c.axvline(0, color=CHARCOAL, lw=0.9, ls=":", zorder=2)
    ax_c.axhline(1.70, color=SLATE, ls="--", lw=0.9, zorder=2)
    ax_c.axhspan(-0.6, 1.70, color="#FEF2F2", alpha=0.32, zorder=0)

    c_halo = dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.88)
    for yi, (lbl, sup, met, col) in zip(yc, specs_c):
        d, lo, hi = get_ci(sup, met)
        ax_c.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=col,
                      ecolor=col, elinewidth=1.9, capsize=3.5, markersize=6.0, zorder=4)
        ax_c.text(hi + 0.010, yi, f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", va="center", ha="left",
                  fontsize=6.8, fontweight="bold", color=col, bbox=c_halo, zorder=5)

    ax_c.text(-0.175, 5.82, "Primary metrics (shared inference)", fontsize=7.0, fontweight="bold", color=NAVY)
    ax_c.text(-0.175, 1.56, "Support-stratified candidate sets (non-additive)", fontsize=7.0, fontweight="bold",
              color=CORAL, va="top")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([s[0] for s in specs_c], fontsize=7.4)
    ax_c.set_xlim(-0.185, 0.375)
    ax_c.set_xticks([-0.15, -0.05, 0.0, 0.05, 0.15, 0.25, 0.35])
    ax_c.set_ylim(-0.60, 6.18)
    ax_c.set_xlabel("Paired Δ (Hier-MTK − ChemTarget+Int) [95% cond. CI]")
    ax_c.set_title("GDSC1: 4-metric lift & support-conditional split", pad=16, fontsize=9.2)

    # ===== Panel d: Descriptive frozen-prediction Shapley fold decomposition =====
    ax_d = fig.add_subplot(gs[1, 1])
    panel_label(ax_d, "d", x=-0.16, y=1.10)
    style_axes(ax_d, "y")

    sub_sf = sf[(sf.record_type == "ndcg_frozen_swap") & (sf.arm == "H2-v3-Combined")]
    blocks = [
        ("DRP", "CTRPv2", 0, "H2-v2", "f0"),
        ("DRP", "CTRPv2", 1, "H2-v2", "f1"),
        ("DRP", "CTRPv2", 2, "H2-v2", "f2"),
        ("DRP", "GDSC2", 0, "H2-v2", "f0"),
        ("DRP", "GDSC2", 1, "H2-v2", "f1"),
        ("DRP", "GDSC2", 2, "H2-v2", "f2"),
        ("DRP", "PRISM20Q2", 0, "H2-v2", "f0"),
        ("DRP", "PRISM20Q2", 1, "H2-v2", "f1"),
        ("DRP", "PRISM20Q2", 2, "H2-v2", "f2"),
        ("CrossScreen", "CTRPv2", 0, "H2-LOSO-Full", "CTRP"),
        ("CrossScreen", "GDSC2", 1, "H2-LOSO-Full", "GDSC2"),
        ("CrossScreen", "PRISM20Q2", 2, "H2-LOSO-Full", "PRISM"),
    ]
    dm_vals, pers_vals, tot_vals = [], [], []
    for coh, sc, fl, ref, _ in blocks:
        m_sub = sub_sf[(sub_sf.cohort == coh) & (sub_sf.screen == sc) &
                       (sub_sf.fold == fl) & (sub_sf.reference == ref)]
        dm_vals.append(float(m_sub[m_sub.metric == "intercept_shapley"]["value"].iloc[0]))
        pers_vals.append(float(m_sub[m_sub.metric == "personalization_shapley"]["value"].iloc[0]))
        tot_vals.append(float(m_sub[m_sub.metric == "total"]["value"].iloc[0]))

    xd = np.arange(len(blocks))
    w = 0.36
    ax_d.axhline(0, color=CHARCOAL, lw=0.9, zorder=2)
    ax_d.axvline(8.5, color=SLATE, lw=1.0, ls="--", zorder=2)
    ax_d.bar(xd - w / 2, dm_vals, w, color=NAVY, label="Drug-mean shift", zorder=3)
    ax_d.bar(xd + w / 2, pers_vals, w, color=AMBER, label="Personalization shift", zorder=3)
    ax_d.scatter(xd, tot_vals, color=CORAL, s=28, zorder=5, marker="D", label="Total ΔNDCG@5")

    for xi, tt in zip(xd, tot_vals):
        off = 0.011 if tt >= 0 else -0.014
        ax_d.text(xi, tt + off, f"{tt:+.2f}", ha="center", va="bottom" if tt >= 0 else "top",
                  fontsize=6.5, fontweight="bold", color=CORAL)

    ax_d.annotate("GDSC2 f1: −0.165\n(93.1% drug-mean shift;\ncompound shifts in Suppl. Table S4)",
                  xy=(4.15, -0.165), xytext=(5.35, -0.195),
                  fontsize=6.5, fontweight="bold", color=CORAL,
                  bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec=CORAL, lw=0.8),
                  arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.95))
    ax_d.text(4.0, 0.175, "DRP (Hier-MTK − Pooled-Tuned; macro −0.006)",
              ha="center", fontsize=7.0, fontweight="bold", color=NAVY)
    ax_d.text(10.0, 0.175, "CrossScreen\n(vs. LOSO-P.)",
              ha="center", fontsize=7.0, fontweight="bold", color=SLATE)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([b[4] for b in blocks], fontsize=6.9)
    for idx_t, lbl_t in enumerate(ax_d.get_xticklabels()):
        if idx_t >= 9:
            lbl_t.set_fontsize(6.2)
            lbl_t.set_rotation(28)
            lbl_t.set_ha("right")
    for sep_x in (2.5, 5.5):
        ax_d.axvline(sep_x, color=GRID, lw=0.8, ls=":", zorder=1)
    for gx, gtxt, gcol in [(1.0, "CTRPv2", NAVY), (4.0, "GDSC2", CORAL), (7.0, "PRISM20Q2", NAVY), (10.0, "CrossScreen", SLATE)]:
        ax_d.text(gx, -0.175, gtxt, transform=ax_d.get_xaxis_transform(), ha="center", va="top",
                  fontsize=7.0, fontweight="bold", color=gcol)
    ax_d.set_ylim(-0.228, 0.222)
    ax_d.set_ylabel("Descriptive ΔNDCG@5")
    ax_d.set_title("Descriptive fold-level decomposition (frozen predictions)", pad=32, fontsize=9.2)
    ax_d.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.015), ncol=3, fontsize=7.0,
                columnspacing=0.75, handletextpad=0.3)

    save(fig, "fig3_hierarchy_gdsc1_stability")


# ---------------------------------------------------------------------------
# Main Figure 4: Controlled Comparison of Five Nonlinear Recipes vs Kernels
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    h3m = pd.read_csv(TABLES / "H3V2_VS_H2V2_E5_METRICS.tsv", sep="\t")
    h3ci = pd.read_csv(TABLES / "H3V2_VS_H2V2_E5_PAIRED_95CI.tsv", sep="\t")

    fig = plt.figure(figsize=(11.4, 7.9))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.08, 1.08], hspace=0.44)

    # ===== Panel a: 3 aligned metric sub-panels for internal Drug-Cold =====
    gs_top = gs_outer[0].subgridspec(1, 3, wspace=0.22)
    dc = h3m[(h3m.scope == "Drug-Cold") & (h3m.support == "all") & (h3m.screen == "macro") &
             (h3m.seed.isin(["mean", "fixed"]))]

    models_all = [
        ("attention", "Attention"),
        ("gbdt", "GBDT"),
        ("film", "FiLM"),
        ("gnn", "GNN"),
        ("Champion", "Hybrid*"),
        ("H2-v1", "Pooled-Base"),
        ("Cchem-int", "ChemTarget+Int"),
        ("H2-v2", "Pooled-Tuned"),
        ("P3B-Shared", "Hier-MTK (Sh.)"),
        ("H2-v3-Combined", r"Hier-MTK ($+\tau f_s$)"),
    ]

    def gdc(m, met):
        r = dc[(dc.model == m) & (dc.metric == met)].iloc[0]
        sd = 0.0 if pd.isna(r["seed_sd"]) else float(r["seed_sd"])
        return float(r["value"]), sd

    ym = np.array([9.4, 8.4, 7.4, 6.4, 5.4, 4.0, 3.0, 2.0, 1.0, -0.4])
    metric_panels = [
        ("ndcg_at_5", "NDCG@5", NAVY, (0.46, 0.745), "Hybrid − Pooled-Tuned:\n−0.075 [−0.078, −0.071]"),
        ("spearman", "Within-drug ρ", TEAL, (0.24, 0.435), "Hybrid − Pooled-Tuned:\n0.000 [−0.005, +0.005] (NS)"),
        ("interaction_spearman", "Interaction ρ", AMBER, (0.13, 0.325), "Hybrid − Pooled-Tuned:\n−0.010 [−0.019, −0.003]"),
    ]

    for idx_p, (met, mlbl, col, xlims, note_txt) in enumerate(metric_panels):
        ax = fig.add_subplot(gs_top[idx_p])
        style_axes(ax, "x")
        if idx_p == 0:
            panel_label(ax, "a", x=-0.46, y=1.08)

        vals_sds = [gdc(m, met) for m, _ in models_all]
        vals = [v for v, _ in vals_sds]
        sds = [s for _, s in vals_sds]

        ax.axhline(4.70, color=SLATE, ls=":", lw=1.0, zorder=2)
        ax.axhline(0.30, color=NAVY, ls="--", lw=1.1, zorder=2)
        ax.axhspan(-1.05, 0.30, color="#EFF6FF", alpha=0.72, zorder=0)

        pt_val = vals[7]
        ax.axvline(pt_val, color=SLATE, ls=":", lw=0.95, alpha=0.8, zorder=1)

        for yi, (m, _), v, sd in zip(ym, models_all, vals, sds):
            mk = "D" if m in ("Champion", "H2-v2", "H2-v3-Combined") else "o"
            c_use = CORAL if m == "Champion" else (NAVY if m == "H2-v3-Combined" else col)
            ax.errorbar(v, yi, xerr=sd if sd > 0 else None, fmt=mk, color=c_use,
                        ecolor=c_use, elinewidth=1.4, capsize=2.2, markersize=5.2, zorder=4)
            ax.text(v + (sd if sd > 0 else 0) + (xlims[1] - xlims[0]) * 0.024, yi, f"{v:.3f}",
                    va="center", ha="left", fontsize=6.7,
                    fontweight="bold" if m in ("Champion", "H2-v2", "H2-v3-Combined") else "normal",
                    color=c_use)

        if idx_p == 0:
            ax.set_yticks(ym)
            ax.set_yticklabels([l for _, l in models_all], fontsize=7.4)
            ax.text(xlims[0] + 0.004, 10.12, "Nonlinear (3-seed ± SD)", fontsize=6.4, fontweight="bold", color=CORAL)
            ax.text(xlims[0] + 0.004, 4.62, "Shared / Pooled (Primary)", fontsize=6.3, fontweight="bold", color=SLATE, va="top",
                    bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.85))
            ax.text(xlims[0] + 0.004, 0.16, "Known-screen ref.", fontsize=6.3, fontweight="bold", color=NAVY, va="top")
        else:
            ax.set_yticks(ym)
            ax.set_yticklabels([])

        ax.text(0.98, 0.90, note_txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=5.9, color=CORAL, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=CORAL, lw=0.65))
        ax.set_xlim(xlims)
        ax.set_ylim(-1.05, 10.65)
        ax.set_xlabel(mlbl)
        ax.set_title(f"Drug-Cold (all 1,186): {mlbl}", pad=10, fontsize=8.9)

    # ===== Panel b & c: External Hybrid - Baseline Delta NDCG@5 + GDSC1 Seed Inset =====
    gs_bot = gs_outer[1].subgridspec(1, 3, width_ratios=[1.12, 1.12, 0.78], wspace=0.28)

    ext_scopes = ["GDSC1", "LIMORE", "LICOB", "LICOB18"]
    ext_labels = ["GDSC1\n(66 all / 18 unobs)", "LIMORE\n(68 all / 9 unobs)",
                  "LICOB\n(76 all / 21 unobs)", "LICOB18*\n(18 all / 9 unobs)"]
    baselines_b = [
        ("H2-v2", "vs. Pooled-Tuned", TEAL, "o"),
        ("Cchem-int", "vs. ChemTarget+Int", AMBER, "s"),
        ("P3B-Shared", "vs. Hier-MTK (Shared)", SKY, "^"),
        ("H2-v3-Combined", "vs. Hier-MTK (selected)", NAVY, "D"),
    ]
    y_base = np.array([3.0, 2.0, 1.0, 0.0])

    facets = [
        ("all", "External All-Drug ΔNDCG@5 (shared)", (-0.11, 0.22), False, "b"),
        ("lincs_unobs", "LINCS-Unobserved ΔNDCG@5\n(all 16 correlated point Δ negative)", (-0.32, 0.03), True, ""),
    ]
    for f_idx, (sup, title, xlims, is_unobs, plbl) in enumerate(facets):
        ax = fig.add_subplot(gs_bot[f_idx])
        style_axes(ax, "x")
        if plbl:
            panel_label(ax, plbl, x=-0.34, y=1.14)
        ax.axvline(0.0, color=CHARCOAL, lw=0.95, ls=":", zorder=2)
        if is_unobs:
            ax.axvspan(xlims[0], 0.0, color="#FEF2F2", alpha=0.45, zorder=0)

        for si, sc in enumerate(ext_scopes):
            by = y_base[si]
            for bi, (bl, bl_lbl, col, mk) in enumerate(baselines_b):
                r = h3ci[(h3ci.scope == sc) & (h3ci.support == sup) & (h3ci.screen == "macro") &
                         (h3ci.model == "Champion") & (h3ci.baseline == bl) & (h3ci.metric == "ndcg_at_5")].iloc[0]
                d, lo, hi = float(r["delta"]), float(r["lo95"]), float(r["hi95"])
                yy = by + (1.5 - bi) * 0.18
                mfc = "white" if is_unobs else col
                lbl = bl_lbl if (f_idx == 0 and si == 0) else None
                ax.errorbar(d, yy, xerr=[[d - lo], [hi - d]], fmt=mk, color=col,
                            markerfacecolor=mfc, markeredgewidth=1.15,
                            ecolor=col, elinewidth=1.35, capsize=2.3, markersize=4.8,
                            label=lbl, zorder=4)
            if si < len(ext_scopes) - 1:
                ax.axhline(by - 0.50, color=GRID, lw=0.75, zorder=1)

        ax.set_yticks(y_base)
        if f_idx == 0:
            ax.set_yticklabels(ext_labels, fontsize=7.5)
            ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(1.10, 1.02),
                      ncol=4, fontsize=7.2, columnspacing=1.0, handletextpad=0.35)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(xlims)
        ax.set_ylim(-0.55, 3.55)
        ax.set_xlabel("Hybrid − Baseline ΔNDCG@5 [95% cond. CI]")
        ax.set_title(title, pad=26 if f_idx == 0 else 23, fontsize=8.4)

    # Panel c: GDSC1 per-seed Hybrid - Hier-MTK variability
    ax_s = fig.add_subplot(gs_bot[2])
    panel_label(ax_s, "c", x=-0.16, y=1.14)
    style_axes(ax_s, "x")

    comb_g1 = float(h3m[(h3m.scope == "GDSC1") & (h3m.support == "all") & (h3m.screen == "macro") &
                        (h3m.model == "H2-v3-Combined") & (h3m.metric == "ndcg_at_5")]["value"].iloc[0])
    seeds = ["11711", "11729", "11743"]
    s_vals = []
    for sd_id in seeds:
        v = float(h3m[(h3m.scope == "GDSC1") & (h3m.support == "all") & (h3m.screen == "macro") &
                      (h3m.model == "Champion") & (h3m.seed == sd_id) & (h3m.metric == "ndcg_at_5")]["value"].iloc[0])
        s_vals.append((sd_id, v, v - comb_g1))
    mean_row = h3ci[(h3ci.scope == "GDSC1") & (h3ci.support == "all") & (h3ci.screen == "macro") &
                    (h3ci.model == "Champion") & (h3ci.baseline == "H2-v3-Combined") & (h3ci.metric == "ndcg_at_5")].iloc[0]
    md, mlo, mhi = float(mean_row["delta"]), float(mean_row["lo95"]), float(mean_row["hi95"])

    ys = np.array([3.0, 2.0, 1.0, -0.25])
    ax_s.axvline(0.0, color=CHARCOAL, lw=0.95, ls=":", zorder=2)
    ax_s.axhline(0.38, color=SLATE, ls="--", lw=0.85, zorder=2)
    for yi, (sd_id, abs_v, dv) in zip(ys[:3], s_vals):
        ax_s.scatter(dv, yi, marker="D", s=40, color=CORAL, zorder=4)
        off_x = 0.004 if dv >= 0 else -0.004
        if dv < -0.05:
            ax_s.text(dv + 0.005, yi, f"{dv:+.3f} ({abs_v:.3f})", va="center", ha="left",
                      fontsize=6.6, color=CORAL, fontweight="bold")
        else:
            ax_s.text(dv + off_x, yi + 0.24, f"{dv:+.3f} ({abs_v:.3f})", va="bottom", ha="center",
                      fontsize=6.5, color=CORAL, fontweight="bold")

    ax_s.errorbar(md, ys[3], xerr=[[md - mlo], [mhi - md]], fmt="s", color=NAVY,
                  ecolor=NAVY, elinewidth=1.7, capsize=3.0, markersize=5.5, zorder=4)
    ax_s.text(mhi + 0.004, ys[3], f"{md:+.3f}", va="center", ha="left",
              fontsize=6.8, fontweight="bold", color=NAVY)
    ax_s.text(0.03, 0.04, "Between-seed SD = 0.041\n(not in fixed-panel CI)",
              transform=ax_s.transAxes, ha="left", va="bottom", fontsize=6.2, color=SLATE,
              bbox=dict(boxstyle="round,pad=0.16", fc="#F8FAFC", ec=GRID, lw=0.65))

    ax_s.set_yticks(ys)
    ax_s.set_yticklabels(["Seed 11711", "Seed 11729", "Seed 11743", "3-seed mean"], fontsize=7.3)
    ax_s.set_xlim(-0.085, 0.045)
    ax_s.set_ylim(-0.95, 3.60)
    ax_s.set_xlabel("ΔNDCG@5 vs. Hier-MTK")
    ax_s.set_title("GDSC1 seed variability\n(Hybrid − Hier-MTK)", pad=22, fontsize=8.8)

    save(fig, "fig4_nonlinear_comparison")


# ---------------------------------------------------------------------------
# Main Figure 5: Double-Cold Gate, HCC Cohorts (3-dec rho in 5b), & Shortlist
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    e1_m = pd.read_csv(TABLES / "E1_E4_E5_METRICS.tsv", sep="\t")
    h3m = pd.read_csv(TABLES / "H3V2_VS_H2V2_E5_METRICS.tsv", sep="\t")
    jac = pd.read_csv(TABLES / "E5_TOP5_DIVERSITY_JACCARD.tsv", sep="\t")
    e3m = pd.read_csv(E3_DIR / "E3_METRICS.tsv", sep="\t")
    e3ci = pd.read_csv(E3_DIR / "E3_PAIRED_95CI.tsv", sep="\t")
    exp01_ci = pd.read_csv(REBUTTAL_RUN / "exp01_e3_hier_mtk/E3_HIER_MTK_PAIRED_95CI.tsv", sep="\t", low_memory=False)

    fig = plt.figure(figsize=(11.5, 8.0))
    gs = fig.add_gridspec(2, 2, left=0.16, right=0.985, top=0.93, bottom=0.08,
                          height_ratios=[1.12, 1.04], width_ratios=[1.12, 1.08],
                          hspace=0.48, wspace=0.40)

    # ===== Panel a: Double-cold paired Delta rho with scoped +0.020 threshold =====
    ax_a = fig.add_subplot(gs[0, 0])
    panel_label(ax_a, "a", x=-0.34, y=1.09)
    style_axes(ax_a, "x")

    sub_e3 = e3m[(e3m["mode"] == "E3-Nested") & (e3m["reference"] == "REF-EXCLUDED") &
                 (e3m["support"] == "common_REF-EXCLUDED_LINCS") & (e3m["screen"] == "macro") &
                 (e3m["metric"] == "spearman")]
    c1_abs = float(sub_e3[sub_e3["arm"] == "C1"]["value"].iloc[0])

    sub_old = e3ci[(e3ci["mode"] == "E3-Nested") & (e3ci["reference"] == "REF-EXCLUDED") &
                   (e3ci["support"] == "common_REF-EXCLUDED_LINCS") & (e3ci["metric"] == "spearman") &
                   (e3ci["cohort"] == "DRP") & (e3ci["resampling"] == "scaffold_x_lineage")]

    sub_new = exp01_ci[(exp01_ci["cohort"] == "DRP") & (exp01_ci["policy"] == "E3-Nested-HierMTK") &
                       (exp01_ci["reference"] == "REF-EXCLUDED") & (exp01_ci["support"] == "common_REF-EXCLUDED_LINCS") &
                       (exp01_ci["screen"] == "macro") & (exp01_ci["metric"] == "spearman") &
                       (exp01_ci["resampling"] == "scaffold_x_lineage")]

    gate_specs = [
        ("new", "E3-Nested-HierMTK/REF-EXCLUDED/P3B-InScreen - E3-Nested/REF-EXCLUDED/C1",
         "Hier-MTK (Known)\n− ChemTarget", NAVY, "D", 6.2, True),
        ("new", "E3-Nested-HierMTK/REF-EXCLUDED/P3B-Shared - E3-Nested/REF-EXCLUDED/C1",
         "Hier-MTK (Shared)\n− ChemTarget", TEAL, "D", 6.2, True),
        ("old", "H2-v1 - C1", "Pooled-Base\n− ChemTarget", SLATE, "o", 5.2, False),
        ("old", "H2-v2 - C1", "Pooled-Tuned\n− ChemTarget", CORAL, "s", 5.6, False),
    ]
    ctrl_specs = [
        ("new", "E3-Nested-HierMTK/REF-EXCLUDED/P3B-InScreen - E3-Nested/REF-EXCLUDED/H2-v2",
         "Hier-MTK (Known)\n− Pooled-Tuned", SKY, "o", 5.2),
        ("new", "E3-Nested-HierMTK/REF-EXCLUDED/P3B-Shared - E3-Nested-HierMTK/REF-EXCLUDED/Hier-MTK-C2-Shared",
         "Hier-MTK (Sh.)\n− Avail-Mask*", CYAN, "o", 5.2),
        ("new", "E3-Nested-HierMTK/REF-EXCLUDED/P3B-Shared - E3-Nested-HierMTK/REF-EXCLUDED/Hier-MTK-C3-Shared",
         "Hier-MTK (Sh.)\n− Perm-LINCS*", VIOLET, "o", 5.2),
        ("new", "E3-Nested-HierMTK/REF-EXCLUDED/P3B-InScreen - E3-Nested-HierMTK/REF-EXCLUDED/P3B-Shared",
         "Hier-MTK (Known)\n− Hier-MTK (Sh.)", AMBER, "s", 5.2),
    ]

    y_gate = np.array([7.65, 6.65, 5.65, 4.65])
    y_ctrl = np.array([3.10, 2.10, 1.10, 0.10])
    div_y = 3.92

    ax_a.axhspan(div_y, 8.75, color="#EFF6FF", alpha=0.58, zorder=0)
    ax_a.axhline(div_y, color=NAVY, lw=1.0, ls="--", zorder=2)
    ax_a.axvline(0.0, color=CHARCOAL, lw=0.95, ls=":", zorder=2)

    ax_a.plot([0.020, 0.020], [div_y, 8.65], color=CORAL, lw=1.4, ls="--", zorder=3)
    ax_a.text(0.0210, 8.60, "+0.020 point threshold\n(vs. ChemTarget only)", fontsize=6.1,
              fontweight="bold", color=CORAL, va="top", ha="left")

    lbl_halo = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.86)
    for yi, (src, con, _, col, mk, ms, is_pass) in zip(y_gate, gate_specs):
        df_s = sub_new if src == "new" else sub_old
        r = df_s[df_s["contrast"] == con].iloc[0]
        d, lo, hi = float(r["delta"]), float(r["lo95"]), float(r["hi95"])
        ax_a.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt=mk, color=col,
                      ecolor=col, elinewidth=1.7, capsize=2.8, markersize=ms, zorder=4)
        tag = f"{d:+.3f} (pass)" if is_pass else (f"{d:+.3f} (<0.020)" if con == "H2-v2 - C1" else f"{d:+.3f}")
        ax_a.text(hi + 0.0012, yi, tag, va="center", ha="left",
                  fontsize=6.6, fontweight="bold", color=col, bbox=lbl_halo, zorder=5)

    for yi, (_, con, _, col, mk, ms) in zip(y_ctrl, ctrl_specs):
        r = sub_new[sub_new["contrast"] == con].iloc[0]
        d, lo, hi = float(r["delta"]), float(r["lo95"]), float(r["hi95"])
        ax_a.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt=mk, color=col,
                      ecolor=col, elinewidth=1.6, capsize=2.6, markersize=ms, zorder=4)
        tag = f"{d:+.3f} (CI spans 0)" if "P3B-Shared" in con and "InScreen" in con else f"{d:+.3f}"
        ax_a.text(hi + 0.0012, yi, tag, va="center", ha="left",
                  fontsize=6.5, fontweight="bold", color=col, bbox=lbl_halo, zorder=5)

    ax_a.text(-0.006, 8.60, "Primary gate (vs. ChemTarget)", fontsize=6.4, fontweight="bold", color=NAVY, ha="left", va="top")
    ax_a.text(-0.006, div_y - 0.12, "Matched controls* & Known vs. Shared", fontsize=6.3, fontweight="bold", color=SLATE, ha="left", va="top")

    ax_a.text(0.02, 0.02,
              f"ChemTarget ρ={c1_abs:.3f} (699 obs; 980-fam×scaff, LINCS excl.)\n"
              f"All 5 gates & fixed-HP sensitivity (Sh.+0.022, Kn.+0.028): Suppl. Table S8",
              transform=ax_a.transAxes, va="bottom", ha="left", fontsize=5.8, color=CHARCOAL,
              bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDFA", ec=TEAL, lw=0.7))

    y_all = np.concatenate([y_gate, y_ctrl])
    lbl_all = [s[2] for s in gate_specs] + [s[2] for s in ctrl_specs]
    ax_a.set_yticks(y_all)
    ax_a.set_yticklabels(lbl_all, fontsize=6.8)
    ax_a.set_xlim(-0.007, 0.061)
    ax_a.set_ylim(-1.65, 8.78)
    ax_a.set_xlabel("Paired Δ within-drug ρ [95% crossed CI]")
    ax_a.set_title("Double-cold: Hier-MTK passes primary gate", pad=16, fontsize=9.1)

    def get_ext(cohort, sup, arm, met):
        if arm == "Champion":
            sup_map = {"all": "all", "lincs_observed": "lincs_obs"}[sup]
            r = h3m[(h3m.scope == cohort) & (h3m.support == sup_map) & (h3m.screen == "macro") &
                    (h3m.model == "Champion") & (h3m.seed == "mean") & (h3m.metric == met)].iloc[0]
            return float(r["value"])
        r = e1_m[(e1_m.cohort == cohort) & (e1_m.support == sup) & (e1_m.screen == "macro") &
                 (e1_m.arm == arm) & (e1_m.metric == met)].iloc[0]
        return float(r["value"])

    arms_hcc = [
        ("Cchem-int", "ChemTarget+Int", AMBER),
        ("H2-v2", "Pooled-Tuned", SKY),
        ("H2-v3-Combined", "Hier-MTK", NAVY),
        ("Champion", "Hybrid", VIOLET),
        ("P3A-ScreenDebiased", "Screen-Std", CORAL),
    ]

    # ===== Panel b: HCC LINCS-observed within-drug rho (uniform 3-decimal raw labels) =====
    ax_b = fig.add_subplot(gs[0, 1])
    panel_label(ax_b, "b", x=-0.18, y=1.15)
    style_axes(ax_b, "y")

    cohorts_b = [
        ("LIMORE", "2D LIMORE\n(59 obs / 68; 50 lines)"),
        ("LICOB", "3D LICOB\n(55 obs / 76; 38 donors)"),
        ("LICOB18", "3D LICOB18*\n(9 obs / 18; same 38)"),
    ]
    xb = np.arange(len(cohorts_b))
    bw = 0.155
    ax_b.axhline(0, color=CHARCOAL, lw=0.85, zorder=2)
    for ai, (arm, lbl, col) in enumerate(arms_hcc):
        rhos_c = [get_ext(c, "lincs_observed", arm, "spearman") for c, _ in cohorts_b]
        offs = xb + (ai - 2.0) * bw
        ax_b.bar(offs, rhos_c, bw * 0.90, color=col, label=lbl, edgecolor="white", lw=0.5, zorder=3)
        for ci, (ox, rv) in enumerate(zip(offs, rhos_c)):
            s3 = fmt_rho3(rv)
            if arm in ("Cchem-int", "H2-v3-Combined", "Champion", "P3A-ScreenDebiased"):
                if ci == 0 and arm == "Cchem-int":
                    ax_b.text(ox - 0.015, rv + 0.008, s3, ha="center", va="bottom",
                              fontsize=5.8, color=col, fontweight="bold")
                elif ci == 0 and arm == "H2-v3-Combined":
                    ax_b.text(ox - 0.015, rv + 0.008, s3, ha="center", va="bottom",
                              fontsize=5.8, color=col, fontweight="bold")
                elif ci == 0 and arm == "Champion":
                    ax_b.text(ox + 0.045, rv + 0.025, s3, ha="center", va="bottom",
                              fontsize=5.8, color=col, fontweight="bold")
                elif ci == 0 and arm == "P3A-ScreenDebiased":
                    ax_b.text(ox + 0.01, rv + 0.008, s3, ha="center", va="bottom",
                              fontsize=5.8, color=col, fontweight="bold")
                elif ci == 1 and arm == "Cchem-int":
                    continue
                elif ci == 1 and arm == "Champion":
                    ax_b.text(ox, -0.011, s3, ha="center", va="top",
                              fontsize=5.8, color=col, fontweight="bold")
                elif ci == 2 and arm == "Cchem-int":
                    ax_b.text(ox - 0.02, rv - 0.010, s3, ha="center", va="top",
                              fontsize=5.8, color=col, fontweight="bold")
                elif ci == 2 and arm == "H2-v3-Combined":
                    ax_b.text(ox, 0.010, s3, ha="center", va="bottom",
                              fontsize=5.8, color=col, fontweight="bold")
                elif ci == 2 and arm == "Champion":
                    ax_b.text(ox + 0.025, rv - 0.010, s3, ha="center", va="top",
                              fontsize=5.8, color=col, fontweight="bold")
                else:
                    ypos = rv + 0.008 if rv >= 0 else rv - 0.010
                    ax_b.text(ox, ypos, s3, ha="center", va="bottom" if rv >= 0 else "top",
                              fontsize=5.8, fontweight="bold", color=col)

    ax_b.annotate("Screen-Std: LICOB obs ρ=0.110\n(degrades DRP/GDSC1 ρ)",
                  xy=(1 + 2 * bw, 0.145), xytext=(0.72, 0.258),
                  fontsize=6.5, color=CORAL, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=CORAL, lw=0.75),
                  arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([l for _, l in cohorts_b], fontsize=7.0)
    ax_b.set_ylim(-0.160, 0.385)
    ax_b.set_ylabel("LINCS-obs within-drug ρ")
    ax_b.set_title("HCC cohorts: within-drug correlation (LINCS-observed support)", pad=32, fontsize=8.9)
    ax_b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=3,
                fontsize=6.9, columnspacing=0.75, handletextpad=0.3)

    # ===== Panel c: HCC All-drug NDCG@5 =====
    ax_c = fig.add_subplot(gs[1, 0])
    panel_label(ax_c, "c", x=-0.24, y=1.10)
    style_axes(ax_c, "y")

    cohorts_c = [
        ("LIMORE", "2D LIMORE\n(68 all drugs; 50 lines)"),
        ("LICOB", "3D LICOB\n(76 all drugs; 38 donors)"),
        ("LICOB18", "3D LICOB18*\n(18 all drugs; same 38)"),
    ]
    xc3 = np.arange(len(cohorts_c))
    for ai, (arm, lbl, col) in enumerate(arms_hcc):
        nd_c = [get_ext(c, "all", arm, "ndcg_at_5") for c, _ in cohorts_c]
        offs = xc3 + (ai - 2.0) * bw
        ax_c.bar(offs, nd_c, bw * 0.90, color=col, label=lbl, edgecolor="white", lw=0.5, zorder=3)
        for ci, (ox, v) in enumerate(zip(offs, nd_c)):
            if arm in ("H2-v2", "H2-v3-Combined", "Champion", "P3A-ScreenDebiased"):
                if ci == 0 and arm in ("H2-v2", "P3A-ScreenDebiased"):
                    continue
                if ci == 1 and arm == "P3A-ScreenDebiased":
                    ax_c.text(ox + 0.02, v + 0.012, f"{v:.2f}", ha="left", va="bottom", fontsize=6.2, color=col, fontweight="bold")
                elif ci == 1 and arm == "H2-v3-Combined":
                    ax_c.text(ox - 0.02, v + 0.012, f"{v:.2f}", ha="right", va="bottom", fontsize=6.2, color=col, fontweight="bold")
                elif ci == 2 and arm == "Champion":
                    ax_c.text(ox - 0.01, v + 0.016, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, color=col, fontweight="bold")
                elif ci == 2 and arm == "P3A-ScreenDebiased":
                    ax_c.text(ox + 0.04, v + 0.012, f"{v:.2f}", ha="left", va="bottom", fontsize=6.3, color=col, fontweight="bold")
                elif ci == 2 and arm == "H2-v3-Combined":
                    ax_c.text(ox - 0.02, v + 0.012, f"{v:.2f}", ha="right", va="bottom", fontsize=6.2, color=col, fontweight="bold")
                elif arm in ("H2-v3-Combined", "Champion"):
                    ax_c.text(ox, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=col, fontweight="bold")

    ax_c.text(0.02, 0.95,
              "Different support scope from b (all-drug panels):\n"
              "High NDCG@5 (0.64–0.77) co-exists with weak/negative\n"
              "LICOB donor ρ; cohorts differ in assay, drugs & format",
              transform=ax_c.transAxes, va="top", ha="left", fontsize=6.2, color=CHARCOAL,
              bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec=SLATE, lw=0.7))

    ax_c.set_xticks(xc3)
    ax_c.set_xticklabels([l for _, l in cohorts_c], fontsize=7.0)
    ax_c.set_ylim(0.0, 0.99)
    ax_c.set_ylabel("All-drug Top-5 NDCG@5")
    ax_c.set_title("HCC cohorts: Top-5 ranking (all-drug support; *subset)", pad=12, fontsize=8.9)

    # ===== Panel d: Shortlist agreement vs diversity =====
    ax_d = fig.add_subplot(gs[1, 1])
    panel_label(ax_d, "d", x=-0.18, y=1.10)
    style_axes(ax_d, "both")

    j980 = jac[(jac.screen == "macro") & (jac.support == "all") & (jac.scheme == "980-family")]

    def gj(coh, arm, met):
        r = j980[(j980.cohort == coh) & (j980.arm == arm) & (j980.metric == met)].iloc[0]
        return float(r["value"]), float(r["lo95"]), float(r["hi95"])

    cohs_j = [("DRP", NAVY), ("GDSC1", TEAL), ("LIMORE", AMBER), ("LICOB", CORAL)]
    arms_j = [
        ("F01-only", "o", "Potency-Only"),
        ("Cchem-int", "s", "ChemTarget+Int"),
        ("H2-v2", "^", "Pooled-Tuned"),
        ("H2-v3-Combined", "D", "Hier-MTK"),
    ]

    for coh, col in cohs_j:
        for arm, mk, _ in arms_j:
            jt, jlo, jhi = gj(coh, arm, "top5_jaccard_vs_truth")
            idist, ilo, ihi = gj(coh, arm, "inter_sample_top5_jaccard_distance")
            ax_d.errorbar(idist, jt, xerr=[[idist - ilo], [ihi - idist]],
                          yerr=[[jt - jlo], [jhi - jt]], fmt=mk, color=col,
                          markersize=6.2, elinewidth=1.2, capsize=2.2, zorder=4)

    h_coh = [Line2D([0], [0], color=col, marker="o", lw=0, markersize=5.8, label=coh) for coh, col in cohs_j]
    h_arm = [Line2D([0], [0], color=CHARCOAL, marker=mk, lw=0, markersize=5.4, label=lbl) for _, mk, lbl in arms_j]
    leg1 = ax_d.legend(handles=h_coh, frameon=False, loc="upper left", title="Cohort", title_fontsize=7.2, fontsize=6.9)
    ax_d.add_artist(leg1)
    ax_d.legend(handles=h_arm, frameon=False, loc="lower right", title="Model", title_fontsize=7.2, fontsize=6.8)

    ax_d.annotate("LICOB Hier-MTK:\ndist=0.035 (near-const.)",
                  xy=(0.0346, 0.064), xytext=(-0.02, 0.118),
                  fontsize=6.5, color=CORAL, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec=CORAL, lw=0.7),
                  arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))
    ax_d.annotate("GDSC1 Hier-MTK:\noverlap=0.279, dist=0.622",
                  xy=(0.6217, 0.2791), xytext=(0.24, 0.287),
                  fontsize=6.7, color=TEAL, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))

    ax_d.set_xlim(-0.04, 0.70)
    ax_d.set_ylim(0.01, 0.330)
    ax_d.set_xlabel("Inter-sample Top-5 Jaccard distance [sample-cluster 95% CI]")
    ax_d.set_ylabel("Top-5 Jaccard overlap vs. truth [sample-cluster 95% CI]")
    ax_d.set_title("Shortlist agreement vs. diversity (sample-cluster CIs)", pad=12, fontsize=8.9)

    save(fig, "fig5_generalization_boundaries")


# ---------------------------------------------------------------------------
# Supplementary Figure S1: Discrete Hierarchical tau Sensitivity
# ---------------------------------------------------------------------------
def make_figS1() -> None:
    tau_df = pd.read_csv(E5_SCORE / "E5_TAU_AND_PARETO_DIAGNOSTIC.tsv", sep="\t", low_memory=False)
    tc = tau_df[(tau_df["kind"] == "tau_curve") & (tau_df["support"] == "lincs_observed")].copy()
    tc["tau_f"] = tc["tau"].astype(float)

    taus = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    tau_lbls = ["0\n(pooled)", "0.25", "0.5", "1", "2", "4"]
    xt = np.arange(len(taus))

    def get_tau_curve(coh, mode):
        sub = tc[(tc["cohort"] == coh) & (tc["mode"] == mode)]
        return [float(sub[sub["tau_f"] == t]["spearman"].iloc[0]) for t in taus]

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    style_axes(ax, "both")

    curves = [
        (r"DRP Known-screen ($+\tau f_s$)", "DRP", "in_screen", NAVY, "o-"),
        (r"DRP Shared ($\tau f_s = 0$)", "DRP", "shared", SKY, "s--"),
        ("LIMORE Shared", "LIMORE", "shared", TEAL, "^-"),
        ("GDSC1 Shared", "GDSC1", "shared", AMBER, "D-"),
        ("CrossScreen Shared", "CrossScreen", "shared", CORAL, "v-"),
    ]
    ax.axvline(0.5, color=SLATE, ls=":", lw=1.0, zorder=2)
    for lbl, coh, md, col, sty in curves:
        ys = get_tau_curve(coh, md)
        ax.plot(xt, ys, sty, color=col, lw=1.9, markersize=5.8, label=lbl, zorder=4)
        ax.text(xt[0] - 0.10, ys[0], f"{ys[0]:.3f}", va="center", ha="right", fontsize=7.0, color=col)
        ax.text(xt[-1] + 0.12, ys[-1], f"{ys[-1]:.3f}", va="center", ha="left", fontsize=7.4,
                fontweight="bold", color=col)

    ax.set_xticks(xt)
    ax.set_xticklabels(tau_lbls, fontsize=8.1)
    ax.set_xlim(-0.65, 5.75)
    ax.set_ylim(0.115, 0.485)
    ax.set_xlabel(r"Evaluated discrete $\tau$ values in $T = \mathbf{1}\mathbf{1}^\top + \tau I$ (fixed selected $\lambda$ per role)")
    ax.set_ylabel("LINCS-observed within-drug Spearman ρ")
    ax.set_title("Hierarchical τ sensitivity across known-screen and shared inference settings", pad=40, fontsize=9.8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3,
              fontsize=7.4, columnspacing=0.9, handletextpad=0.35)

    save(fig, "figS1_tau_sensitivity")


# ---------------------------------------------------------------------------
# Supplementary Figure S2: Held/core68 Core68 vs Native Evaluator & Repair Audit
# ---------------------------------------------------------------------------
def make_figS2() -> None:
    exp02 = pd.read_csv(REBUTTAL_TABLES / "EXP02_HELD68_NATIVE_TABLE_S8.tsv", sep="\t")
    hc = exp02[exp02["model"] == "Champion"]

    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    style_axes(ax, "x")

    screens_h = ["macro", "CTRPv2", "GDSC2", "PRISM20Q2"]
    mets_h = [
        ("spearman", "Within-drug ρ", TEAL),
        ("interaction_spearman", "Interaction ρ", AMBER),
        ("ndcg_at_5", "NDCG@5", NAVY),
        ("precision_at_5", "Precision@5", SKY),
    ]
    ax.axvline(0.0, color=CHARCOAL, lw=1.0, ls=":", zorder=2)

    yh = np.arange(len(screens_h), dtype=float)[::-1] * 1.45
    for si, sc in enumerate(screens_h):
        base_y = yh[si]
        if si < len(screens_h) - 1:
            ax.axhline(base_y - 0.72, color=GRID, lw=0.8, zorder=1)
        for mi, (met, mlbl, col) in enumerate(mets_h):
            r = hc[(hc["screen"] == sc) & (hc["metric"] == met)].iloc[0]
            dc68, loc68, hic68 = float(r["delta_core68"]), float(r["lo95_core68"]), float(r["hi95_core68"])
            dnat, lonat, hinat = float(r["delta_native"]), float(r["lo95_native"]), float(r["hi95_native"])
            yy_c68 = base_y + (1.5 - mi) * 0.28 + 0.055
            yy_nat = base_y + (1.5 - mi) * 0.28 - 0.055
            ax.errorbar(dc68, yy_c68, xerr=[[dc68 - loc68], [hic68 - dc68]], fmt="o", color=col,
                        ecolor=col, elinewidth=1.55, capsize=2.4, markersize=4.8, zorder=4)
            ax.errorbar(dnat, yy_nat, xerr=[[dnat - lonat], [hinat - dnat]], fmt="s", color=col,
                        markerfacecolor="white", markeredgewidth=1.2,
                        ecolor=col, elinewidth=1.25, capsize=2.2, markersize=4.5, alpha=0.92, zorder=4)
            if sc == "macro":
                ax.text(min(loc68, lonat) - 0.0022, (yy_c68 + yy_nat) / 2,
                        f"{dc68:+.3f} / {dnat:+.3f}", va="center", ha="right",
                        fontsize=6.9, fontweight="bold", color=col)
            elif sc == "GDSC2" and met == "ndcg_at_5":
                ax.text(hinat + 0.0018, yy_nat, f"Native {dnat:+.3f} [{lonat:+.3f}, {hinat:+.3f}]",
                        va="center", ha="left", fontsize=6.5, fontweight="bold", color=NAVY)

    h_c = [
        Line2D([0], [0], color=TEAL, marker="o", lw=1.6, markersize=4.8, label="Within-drug ρ"),
        Line2D([0], [0], color=AMBER, marker="o", lw=1.6, markersize=4.8, label="Interaction ρ"),
        Line2D([0], [0], color=NAVY, marker="o", lw=1.6, markersize=4.8, label="NDCG@5"),
        Line2D([0], [0], color=SKY, marker="o", lw=1.6, markersize=4.8, label="Precision@5"),
        Line2D([0], [0], color=CHARCOAL, marker="o", lw=0, markersize=4.8, label="Core68 evaluator (●)"),
        Line2D([0], [0], color=CHARCOAL, marker="s", markerfacecolor="white", markeredgewidth=1.2,
               lw=0, markersize=4.6, label="Native evaluator (□)"),
    ]
    ax.text(0.02, 0.03,
            "Multi-component objective-repair sensitivity:\n"
            "3/4 affected selected configs changed; 0/15 split-winner changes (+0.000 shift)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.7, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=NAVY, lw=0.75))

    ax.set_yticks(yh)
    ax.set_yticklabels(["Macro\n(3 screens)", "CTRPv2", "GDSC2", "PRISM20Q2"], fontsize=8.2)
    ax.set_xlim(-0.072, 0.034)
    ax.set_ylim(-1.42, yh[0] + 0.65)
    ax.set_xlabel("Selected nonlinear − Split kernel Δ [95% cond. CI]")
    ax.set_title("Held/core68 evaluator concordance: Core68 (●) vs. Native (□) across 4 metrics",
                 pad=36, fontsize=9.6)
    ax.legend(handles=h_c, frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3,
              fontsize=7.2, columnspacing=0.85, handletextpad=0.35)

    save(fig, "figS2_held68_evaluator_audit")


# ---------------------------------------------------------------------------
# Supplementary Figure S3: Methodological, Provenance & Precision Audits
# ---------------------------------------------------------------------------
def make_figS3() -> None:
    ov = pd.read_csv(TABLES / "H3V2_FAMILY980_SPLIT_OVERLAP.tsv", sep="\t")
    pn = pd.read_csv(TABLES / "H3V2_PARTS_AND_NULL_AUDIT.tsv", sep="\t")
    prov = pd.read_csv(TABLES / "E5_UPSTREAM_PROVENANCE_AND_V1_V2_SENSITIVITY.tsv", sep="\t")
    ef = pd.read_csv(TABLES / "E5_FAMILY980_PAIRED_95CI.tsv", sep="\t")

    fig = plt.figure(figsize=(11.2, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], width_ratios=[1.02, 1.08],
                          hspace=0.44, wspace=0.48)

    # Panel a: Cell-family overlap in legacy evaluation splits
    ax_a = fig.add_subplot(gs[0, 0])
    panel_label(ax_a, "a", x=-0.24, y=1.06)
    style_axes(ax_a, "x")

    sub_ov = ov[~ov["split"].str.startswith("drug-")].copy()
    sub_ov["pct"] = sub_ov["query_rows_crossing_pct"].astype(float)
    sub_ov = sub_ov.iloc[::-1].reset_index(drop=True)
    ya = np.arange(len(sub_ov))
    cols_a = [NAVY if s.startswith("cell-") else TEAL for s in sub_ov["split"]]
    ax_a.barh(ya, sub_ov["pct"], 0.65, color=cols_a, edgecolor="white", zorder=3)
    for yi, (_, r) in enumerate(sub_ov.iterrows()):
        ax_a.text(r["pct"] + 0.06, yi, f"{r['pct']:.2f}% ({int(r['family_overlap_count'])})",
                  va="center", fontsize=6.9, color=CHARCOAL)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(sub_ov["split"], fontsize=7.5)
    ax_a.set_xlim(0, 4.45)
    ax_a.set_xlabel("Cross-family query rows (%) [0% under 991-lineage]")
    ax_a.set_title("Cell-family overlap in legacy evaluation splits", pad=8, fontsize=9.1)
    ax_a.text(0.41, 0.04,
              "Post-hoc exclusion (ΔNDCG@5):\n"
              "Cell-Cold (0.79%): −0.0440 → −0.0437\n"
              "Held68 Core68 (1.47%): −0.0068 → −0.0065\n"
              "Held68 Native (1.47%): −0.0051 → −0.0048",
              transform=ax_a.transAxes, fontsize=6.1, color=CHARCOAL,
              bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=TEAL, lw=0.8))

    # Panel b: Null-surface and floating-point sensitivity
    ax_b = fig.add_subplot(gs[0, 1])
    panel_label(ax_b, "b", x=-0.22, y=1.06)
    style_axes(ax_b, "y")

    dm_rows = pn[(pn.analysis == "clamp_model") & (pn.model == "drug_mean") &
                 (pn.support == "all") & (pn.screen == "macro")]

    def gdm(sc):
        r = dm_rows[dm_rows.scope == sc].iloc[0]
        return float(r["interaction_spearman"]), float(r["interaction_spearman_clamped"])

    dc_raw, dc_cl = gdm("Drug-Cold")
    g1_raw, g1_cl = gdm("GDSC1")
    li_raw, li_cl = gdm("LICOB")
    li_f64 = pn[(pn.analysis == "LICOB_drug_mean_aggregation_diagnostic") & (pn.aggregation == "float64_donor")].iloc[0]
    f64_raw = float(li_f64["interaction_spearman"])

    cats_b = ["Drug-Cold\n(1e−11 res.)", "GDSC1\n(1e−11 res.)", "LICOB\n(float32 ULP)", "LICOB\n(float64)"]
    raw_vals = [dc_raw, g1_raw, li_raw, f64_raw]
    cl_vals = [dc_cl, g1_cl, li_cl, 0.0]

    xb = np.arange(len(cats_b))
    w = 0.34
    ax_b.axhline(0, color=CHARCOAL, lw=0.9, zorder=2)
    ax_b.bar(xb - w / 2, raw_vals, w, color=CORAL, label="Archived native evaluator", zorder=3)
    ax_b.bar(xb + w / 2, cl_vals, w, color=NAVY, label="After 1e−9 residual clamp", zorder=3)

    ax_b.text(0 - w / 2, dc_raw - 0.004, f"{dc_raw:+.4f}", ha="center", va="top", fontsize=6.9, fontweight="bold", color=CORAL)
    ax_b.text(0 + w / 2, 0.003, "0.00", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=NAVY)
    ax_b.text(1 - w / 2, g1_raw - 0.004, f"{g1_raw:+.4f}", ha="center", va="top", fontsize=6.9, fontweight="bold", color=CORAL)
    ax_b.text(1 + w / 2, 0.003, "0.00", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=NAVY)
    ax_b.text(2 - w / 2, li_raw + 0.003, f"{li_raw:+.4f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=CORAL)
    ax_b.text(2 + w / 2, li_cl + 0.003, f"{li_cl:.4f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=NAVY)
    ax_b.text(3, 0.003, "0.00 / 0.00", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=NAVY)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats_b, fontsize=7.5)
    ax_b.set_ylim(-0.070, 0.064)
    ax_b.set_ylabel("Constant drug-mean interaction ρ")
    ax_b.set_title("Null-surface and floating-point sensitivity", pad=8, fontsize=9.1)
    ax_b.legend(frameon=False, loc="upper left", fontsize=7.2)
    ax_b.text(0.98, 0.06, "Max change on non-null\nmodel contrasts: 2.19 × 10⁻⁹",
              transform=ax_b.transAxes, ha="right", va="bottom", fontsize=6.9, fontweight="bold", color=NAVY,
              bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec=NAVY, lw=0.7))

    # Panel c: Base-kernel provenance and strict refitting
    ax_c = fig.add_subplot(gs[1, 0])
    panel_label(ax_c, "c", x=-0.24, y=1.06)
    style_axes(ax_c, "y")

    p3b_sens = prov[prov["comparison"] == "P3-Best"].copy()
    r_v1 = [float(x) for x in p3b_sens["v1_base_absolute_regret"]]
    r_v2 = [float(x) for x in p3b_sens["v2_base_absolute_regret"]]
    roles = list(p3b_sens["role"])

    xr = np.arange(len(roles))
    w = 0.34
    ax_c.bar(xr - w / 2, r_v1, w, color=SLATE, label="Screen-unexposed base", zorder=3)
    ax_c.bar(xr + w / 2, r_v2, w, color=NAVY, label="Archived pooled base", zorder=3)
    for xi, a, b in zip(xr, r_v1, r_v2):
        diff = b - a
        lbl_d = "-5e-5" if abs(diff) < 5e-5 else f"{diff:+.4f}"
        ax_c.text(xi, max(a, b) + 0.0012, lbl_d, ha="center", va="bottom", fontsize=6.5, color=CHARCOAL)

    ax_c.set_xticks(xr)
    ax_c.set_xticklabels(roles, fontsize=7.6)
    ax_c.set_xlim(-0.55, 6.75)
    ax_c.set_ylim(0, 0.050)
    ax_c.set_ylabel("Inner hierarchical minimax regret")
    ax_c.set_title("Base-kernel provenance and strict refitting", pad=8, fontsize=9.1)
    ax_c.legend(frameon=False, loc="upper right", fontsize=6.9)
    ax_c.text(0.30, 0.34,
              "Strict screen-unexposed LOSO refit (CrossScreen):\n"
              "Hier-MTK ΔObs ρ = −0.0013 [−0.0026, +0.0000]\n"
              "Hier-MTK ΔAll NDCG = +0.0060 [+0.0040, +0.0079]\n"
              "(vs. LOSO-Pooled: +0.0123 ρ / −0.0078 NDCG)",
              transform=ax_c.transAxes, fontsize=5.8, color=NAVY, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec=NAVY, lw=0.8))

    # Panel d: Confidence-interval sensitivity to sample grouping
    ax_d = fig.add_subplot(gs[1, 1])
    panel_label(ax_d, "d", x=-0.38, y=1.06)
    style_axes(ax_d, "x")

    go = ef[ef["registered_go_contrast"] == True].copy().sort_values("width_980_over_991")
    name_map = {
        "C1": "ChemTarget",
        "C2": "Avail-Mask",
        "C3": "Perm-LINCS",
        "H2-v2": "Pooled-Tuned",
        "H2-LOSO-Full": "LOSO-Pooled",
        "Sel-LOSO": "LOSO-Pooled",
        "Sel-Pooled": "Pooled-CV",
    }
    short_lbl = []
    for _, r in go.iterrows():
        c = r["cohort"].replace("CrossScreen", "Cross")
        m = "ρ" if r["metric"] == "spearman" else "NDCG"
        ref_raw = r["contrast"].split(" - ")[1]
        ref = name_map.get(ref_raw, ref_raw)
        short_lbl.append(f"{c} {m} vs. {ref}")

    yg = np.arange(len(go))
    wr = go["width_980_over_991"].astype(float).to_numpy()
    ax_d.axvline(1.0, color=CHARCOAL, ls="--", lw=1.0, zorder=2)
    ax_d.axvspan(0.95, 1.05, color="#EFF6FF", alpha=0.65, zorder=0)
    ax_d.hlines(yg, 1.0, wr, color=NAVY, lw=2.0, zorder=3)
    ax_d.scatter(wr, yg, color=TEAL, s=34, zorder=4)
    for yi, v in zip(yg, wr):
        ax_d.text(max(v, 1.0) + 0.004, yi, f"{v:.3f}", va="center", fontsize=6.8, color=CHARCOAL)

    ax_d.text(0.98, 0.05, "12/12 CI sign\nclassifications retained",
              transform=ax_d.transAxes, ha="right", va="bottom",
              fontsize=6.5, fontweight="bold", color=NAVY,
              bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=TEAL, lw=0.75))

    ax_d.set_yticks(yg)
    ax_d.set_yticklabels(short_lbl, fontsize=6.8)
    ax_d.set_xlim(0.94, 1.098)
    ax_d.set_xlabel("CI-width ratio (revised / legacy grouping runs)")
    ax_d.set_title("Confidence-interval sensitivity to sample grouping", pad=8, fontsize=9.1)

    save(fig, "figS3_methodological_audits")


def main() -> None:
    copy_unchanged_figures()
    make_fig3()
    make_fig4()
    make_fig5()
    make_figS1()
    make_figS2()
    make_figS3()
    print("PAPER B V14 ALL 8 FIGURES READY IN:", OUT_DIR)


if __name__ == "__main__":
    main()
