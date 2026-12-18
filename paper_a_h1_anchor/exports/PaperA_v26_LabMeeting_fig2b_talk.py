# Presentation-only redraw of manuscript Fig. 2b (same source data, larger labels, internal titles trimmed)
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
src, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 1.0, "axes.edgecolor": "#2B2D42", "xtick.color": "#2B2D42", "ytick.color": "#2B2D42", "text.color": "#1F2937"})
NAVY, CORAL, TEAL, SLATE, BG_SOFT, CHARCOAL = "#2B4C7E", "#D94A38", "#00897B", "#53657A", "#F8FAFC", "#1F2937"
tis = pd.read_csv(src, sep="\t")
sub = tis[(tis.arm == "H1-v2-Dual-Best") & (tis.k == 5) & (tis.metric == "within_drug_spearman")].dropna(subset=["delta_vs_bsimple"])
order = sub.groupby("tissue").agg(m=("delta_vs_bsimple", "mean")).sort_values("m")
tissues = list(order.index); y = np.arange(len(tissues))
names = {"cns/brain": "CNS/brain", "peripheral nervous system": "Peripheral nervous", "bladder/urinary tract": "Bladder/urinary",
         "ovary/fallopian tube": "Ovary/fallopian", "esophagus/stomach": "Esophagus/stomach", "head and neck": "Head and neck", "soft tissue": "Soft tissue"}
fig, axes = plt.subplots(1, 3, figsize=(7.9, 5.45), sharey=True)
fig.subplots_adjust(left=0.215, right=0.99, top=0.925, bottom=0.175, wspace=0.08)
for i, ((sc, col), ax) in enumerate(zip([("CTRPv2", NAVY), ("GDSC2", CORAL), ("PRISM20Q2", TEAL)], axes)):
    ss = sub[sub.study == sc]; present = set(ss.tissue)
    for yi in y:
        if yi % 2 == 1: ax.axhspan(yi - 0.5, yi + 0.5, color=BG_SOFT, zorder=0)
    ly = tissues.index("liver")
    ax.axhspan(ly - 0.48, ly + 0.48, facecolor="#FEF3C7", edgecolor="#F59E0B", lw=0.8, zorder=1)
    ax.axvline(0, color=SLATE, ls="--", lw=1.0, zorder=2)
    for yi, t in enumerate(tissues):
        if t not in present: ax.text(0.45, yi, "n/e", va="center", ha="center", fontsize=9.5, style="italic", color="#94A3B8")
    for _, r in ss.iterrows():
        yi = tissues.index(r.tissue); v, lo, hi = r.delta_vs_bsimple, r.delta_lo95, r.delta_hi95
        sig = lo > 0
        ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="o", color=col, mfc=(col if sig else "white"), mec=col, mew=1.3, ms=5.2, lw=1.4, capsize=2.0, zorder=4)
        if r.tissue == "liver":
            ax.text(min(hi + 0.03, 0.98), yi, f"n = {int(r.n_groups)}", va="center", ha="left", fontsize=9.5, fontweight="bold", color="#92400E", zorder=5)
    ax.set_xlim(-0.2, 1.22); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1.0"], fontsize=10.5)
    ax.grid(True, axis="x", color="#E5E7EB", lw=0.6); ax.set_axisbelow(True)
    n, k = len(ss), int((ss.delta_lo95 > 0).sum())
    ax.set_title(sc, loc="left", fontsize=11.5, fontweight="bold", pad=14)
    ax.text(0, 1.008, f"CI > 0 in {k}/{n}", transform=ax.transAxes, fontsize=10, color=SLATE, va="bottom")
    ax.set_ylim(-0.6, len(tissues) - 0.4)
axes[0].set_yticks(y); axes[0].set_yticklabels([names.get(t, t.capitalize()) for t in tissues], fontsize=10.5)
axes[1].set_xlabel("Δ per-drug Spearman ρ, Dual (K = 5) − B1 [paired 95% CI]", fontsize=10.5, labelpad=5)
h = [plt.Line2D([], [], marker="o", color=CHARCOAL, mfc=CHARCOAL, ms=5.5, lw=1.3, label="CI above 0"),
     plt.Line2D([], [], marker="o", color=CHARCOAL, mfc="white", mew=1.3, ms=5.5, lw=1.3, label="CI spans 0"),
     Rectangle((0, 0), 1, 1, facecolor="#FEF3C7", edgecolor="#F59E0B", lw=0.8, label="Liver"),
     plt.Line2D([], [], ls="none", label="n/e: < 10 lines")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.6, 0.0), ncol=4, frameon=False, fontsize=10, handletextpad=0.4, columnspacing=1.3)
fig.savefig(out, dpi=300, facecolor="white")
