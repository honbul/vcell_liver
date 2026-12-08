"""Render the HCC cohort contrasts and the exploratory TKI figure from paired TSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DUAL = "H1-v2-Dual-Best"
ANCHOR = "H1-v2-AnchorOnly-Best"
NAVY, TEAL, PURPLE, SLATE = "#25476B", "#007E73", "#725185", "#53657A"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#172D43",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#CCD5DD", "axes.labelcolor": "#172D43",
    "xtick.color": SLATE, "ytick.color": "#172D43", "pdf.fonttype": 42,
})


def panel(ax, limits, title, yrange):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E4EBF1", linewidth=.75)
    ax.axvline(0, color=SLATE, linestyle="--", linewidth=1)
    ax.set(xlim=limits, ylim=yrange, yticks=[])
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))


def marker(ax, y, value, lo, hi, color):
    ax.errorbar(value, y, xerr=[[value - lo], [hi - value]], color=color, fmt="o",
                lw=1.6, markersize=5.5, capsize=2.8, mfc=color if lo > 0 or hi < 0 else "white", zorder=5)


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def figure4():
    data = pd.read_csv(ROOT / "tables/H1V2_LICOB_DUAL_COMPLETE_S8.tsv", sep="\t")
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 4.95), gridspec_kw={"wspace": .13, "left": .295, "right": .984,
                                                                  "bottom": .135, "top": .875})
    groups = (
        ("LIMORE", "LIMORE 2D (50 lines, Q = 60)", 10.6, [
            (DUAL, "B1", 5, "Dual − B1", NAVY),
            (DUAL, DUAL, 0, "Dual − matched K = 0", NAVY),
            (DUAL, ANCHOR, 5, "Dual − Anchor-only", PURPLE)]),
        ("LICOB", "LICOB 3D (38 donors, Q = 68)", 6.55, [
            (DUAL, "B1", 5, "Dual − B1", NAVY),
            (DUAL, DUAL, 0, "Dual − matched K = 0", NAVY),
            (ANCHOR, "B1", 5, "Anchor-only − B1", TEAL),
            (DUAL, ANCHOR, 5, "Dual − Anchor-only", PURPLE)]),
        ("LIMORE_to_LICOB", "LIMORE → LICOB (38 donors, Q = 45)", 1.55, [
            (ANCHOR, "Bsimple", 5, "Anchor-only − B4 (kNN)", TEAL),
            (ANCHOR, ANCHOR, 0, "Anchor-only − matched K = 0", TEAL)])
    )
    source = []
    for i, (metric, title, limits) in enumerate((
        ("within_drug_spearman", "Δ Per-drug Spearman ρ", (-.14, .49)),
        ("ndcg_at_5", "Δ NDCG@5", (-.042, .091)),
        ("precision_at_5", "Δ Precision@5", (-.10, .103)),
        ("interaction_spearman", "Δ Interaction ρ", (-.105, .23)),
    )):
        ax = axes[i]
        panel(ax, limits, title, (-.65, 11.13))
        for study, heading, y, comparisons in groups:
            ax.axhspan(y - .31, y + .35, color="#EAF0F5", zorder=0)
            if i == 0:
                ax.text(-.055, y, heading, transform=ax.get_yaxis_transform(), ha="right", va="center", fontweight="bold", fontsize=9.3)
            for j, (model, ref, k, label, color) in enumerate(comparisons):
                at = y - .87 - .90 * j
                row, = data[(data.study == study) & (data.candidate == f"{model}/5") &
                            (data.comparator == f"{ref}/{k}") & (data.metric == metric)].to_dict("records")
                marker(ax, at, row["delta"], row["lo95"], row["hi95"], color)
                if i == 0:
                    ax.text(-.055, at, label, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9)
                source.append(row | {"display_contrast": label, "reference_k": 0 if ref == "B1" else k})
    fig.text(.98, .025, "Paired 95% CI  •  Filled markers exclude zero", ha="right", color=SLATE, fontsize=9)
    pd.DataFrame(source).to_csv(ROOT / "tables/Figure_4_Source_Data.tsv", sep="\t", index=False)
    save(fig, "fig4_hcc_endpoints_and_tkis")


def supplementary5():
    data = pd.read_csv(ROOT / "tables/H1V2_HCC_TKI_PAIRED_95CI.tsv", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.15), gridspec_kw={"left": .268, "right": .975, "bottom": .15,
                                                                     "top": .77, "wspace": .22})
    fig.text(.06, .94, "In vitro sensitivity ranking for HCC TKIs", fontweight="bold", fontsize=13)
    fig.text(.06, .875, "Exploratory, unadjusted for multiple testing; clinical outcomes not assessed",
             color=SLATE, fontsize=10)
    source = []
    for ax, contrast, title in zip(axes, ("Dual_K5 - B1", "Dual_K5 - AnchorOnly_K5"),
                                   ("Dual − RNA-only B1", "Dual − Anchor-only")):
        panel(ax, (-.65, .76), title, (-.55, 5.7))
        ax.set_xlabel("Paired Δ per-drug Spearman ρ (95% CI)", fontsize=9.6)
        for i, study in enumerate(("LICOB", "LIMORE")):
            color = NAVY if study == "LICOB" else TEAL
            for j, tki in enumerate(("Lenvatinib", "Sorafenib", "Regorafenib")):
                row, = data[(data.study == study) & (data.tki == tki) &
                            (data.arm_or_contrast == contrast)].to_dict("records")
                at = 5.2 - i * 3.05 - j
                if j % 2 == 0:
                    ax.axhspan(at - .47, at + .47, color="#F3F6F8", zorder=0)
                marker(ax, at, row["spearman_rho"], row["lo95"], row["hi95"], color)
                if ax is axes[0]:
                    ax.text(-.045, at, f'{study} · {tki} (n = {row["n_eval"]})',
                            transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9, color=color)
                source.append(row)
    pd.DataFrame(source).to_csv(ROOT / "tables/Figure_S5_Source_Data.tsv", sep="\t", index=False)
    save(fig, "figS5_hcc_tki_exploratory")


if __name__ == "__main__":
    figure4()
    supplementary5()
