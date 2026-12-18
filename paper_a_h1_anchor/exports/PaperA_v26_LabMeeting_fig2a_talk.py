# Presentation-only redraw of manuscript Fig. 2a (same source data and styling; paired-contrast callouts omitted)
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
src, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.0, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 1.0, "axes.edgecolor": "#2B2D42", "xtick.color": "#2B2D42", "ytick.color": "#2B2D42", "text.color": "#1F2937"})
NAVY, CORAL, TEAL, AMBER, SLATE, LIGHT_SLATE, GRID = "#2B4C7E", "#D94A38", "#00897B", "#C96A05", "#53657A", "#94A3B8", "#E5E7EB"
h = pd.read_csv(src, sep="\t"); h = h[h.study == "Tier1-macro"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.15, wspace=0.27)
for ax in (a1, a2):
    ax.grid(True, axis="y", color=GRID, linewidth=0.65); ax.set_axisbelow(True)
ks = [0, 1, 3, 5, 8]
def g(arm, met, k=None):
    q = h[(h.arm == arm) & (h.metric == met)]
    return q[q.k.isin(ks)].sort_values("k") if k is None else q[q.k == k].iloc[0]
for arm, lab, col, mk in [("H1-v2-Dual-Best", "Dual (RNA + K)", NAVY, "o"), ("H1-v2-AnchorOnly-Best", "Anchor-only (K)", CORAL, "s")]:
    for ax, met in ((a1, "within_drug_spearman"), (a2, "ndcg_at_5")):
        q = g(arm, met)
        ax.plot(q.k, q.value, marker=mk, color=col, lw=2.3, ms=6.2, mec="white", mew=0.6, label=lab, zorder=4)
        ax.fill_between(q.k, q.lo95, q.hi95, color=col, alpha=0.15, zorder=2)
b2 = g("B2", "within_drug_spearman", 5)
a1.errorbar([5.0], [b2.value], yerr=[[b2.value - b2.lo95], [b2.hi95 - b2.value]], fmt="D", color=AMBER, ms=6.3, mec="white", mew=0.65, lw=1.7, capsize=3.0, label="B2 shift (K = 5)", zorder=6)
a1.axhline(g("B1", "within_drug_spearman", 5).value, ls="--", color=SLATE, lw=1.35, label="RNA-only B1")
a2.axhline(g("B1", "ndcg_at_5", 5).value, ls="--", color=SLATE, lw=1.35)
b0n = g("B0", "ndcg_at_5", 5).value
a2.axhline(b0n, ls=":", color=LIGHT_SLATE, lw=1.25)
a2.text(-0.15, b0n - 0.0009, "B0 mean\n(0.944)", fontsize=9.5, color=SLATE, va="top", ha="left", linespacing=1.05)
for ax in (a1, a2):
    ax.axvline(5, ls=":", color=TEAL, lw=1.35, alpha=0.9); ax.set_xticks(ks); ax.set_xlim(-0.4, 8.45)
    ax.set_xlabel("Measured anchors, K", fontsize=11); ax.tick_params(labelsize=10)
a1.set_ylabel("Per-drug Spearman ρ (95% CI)", fontsize=10.5); a2.set_ylabel("Top-5 NDCG@5 (95% CI)", fontsize=10.5)
a1.set_ylim(-0.04, 0.64); a2.set_ylim(0.9394, 0.9612)
a1.set_title("Per-drug ρ", loc="left", fontsize=12, fontweight="bold"); a2.set_title("Within-sample NDCG@5", loc="left", fontsize=12, fontweight="bold")
a1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower right", fontsize=9.5, borderpad=0.35, labelspacing=0.28)
fig.savefig(out, dpi=300, facecolor="white")
