# Schematic dose-response curve for the background slide (illustrative, not data)
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
FD = sys.argv[2]
for f in ["Carlito-Regular.ttf", "Carlito-Bold.ttf"]: fm.fontManager.addfont(f"{FD}/{f}")
plt.rcParams.update({"font.family": "Carlito", "font.size": 15})
DK, AC, MU = "#2B3340", "#1F3A5F", "#6B7A8F"
x = np.linspace(0, 7, 200); sig = lambda t: 0.08 + 0.92 / (1 + np.exp(1.6 * (t - 3.6)))
fig, ax = plt.subplots(figsize=(5.7, 2.55), dpi=300)
ax.fill_between(x, 0, sig(x), color=AC, alpha=0.12, lw=0)
ax.plot(x, sig(x), color=DK, lw=2.2)
d = np.linspace(0.3, 6.7, 8); rng = np.random.default_rng(3)
for k in range(2):
    ax.scatter(d, np.clip(sig(d) + rng.normal(0, 0.04, d.size), 0, 1.05), s=26, color=AC, zorder=3, edgecolor="white", lw=0.6)
ax.text(1.35, 0.35, "AUC", color=AC, fontsize=17, fontweight="bold", ha="center")
ax.text(6.95, 0.93, "Lower AUC =\nmore sensitive", color=MU, fontsize=13, ha="right", va="top")
ax.set_xlabel("Drug dose (log scale)", color=MU, fontsize=14); ax.set_ylabel("Viability", color=MU, fontsize=14)
ax.set_xticks([]); ax.set_yticks([0, 1]); ax.set_yticklabels(["0", "1"], color=MU, fontsize=12)
ax.set_xlim(0, 7); ax.set_ylim(0, 1.08)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
for sp in ["left", "bottom"]: ax.spines[sp].set_color(MU)
fig.tight_layout(pad=0.3); fig.savefig(sys.argv[1], facecolor="white")
