"""Draw Fig. 1 of the reproduction report from results/my_results.csv.

Paper value (read from Fig. 3 of Knox et al., AAAI 2024) next to our mean +/- std over 3 seeds,
for each method / condition, at 1,000 and 3,000 noiseless preferences.
Output: fig1.pdf (vector, 3.5 in wide = one IEEE column) and fig1_grayscale_check.png (grayscale render).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 8,
                     "legend.fontsize": 7.5, "font.family": "serif", "mathtext.fontset": "dejavuserif",
                     "pdf.fonttype": 42, "hatch.linewidth": 0.6})

df = pd.read_csv("results/my_results.csv")
order = [("with_abs", "greedy A*hat"), ("no_abs", "greedy A*hat"),
         ("with_abs", "greedy Q* (r = A*hat)"), ("no_abs", "greedy Q* (r = A*hat)")]
labels = [r"$\hat{A}^*$" + "\n+abs", r"$\hat{A}^*$" + "\n$-$abs", r"$Q^*_{r=\hat{A}^*}$" + "\n+abs", r"$Q^*_{r=\hat{A}^*}$" + "\n$-$abs"]
# Okabe-Ito colourblind-safe colours; different hatching keeps the two series distinct in grayscale.
C_PAPER, C_OURS = "#E69F00", "#0072B2"

sizes = sorted(df.num_prefs.unique())
fig, axes = plt.subplots(1, len(sizes), figsize=(3.5, 2.3), sharey=True, squeeze=False)
axes = axes[0]
x = np.arange(len(order)); w = 0.38
for ax, n in zip(axes, sizes):
    sub = df[df.num_prefs == n].set_index(["condition", "method"])
    paper = np.array([sub.loc[k, "paper_pct"] for k in order])
    mean = np.array([sub.loc[k, "my_pct_mean"] for k in order])
    std = np.array([sub.loc[k, "my_pct_std"] for k in order])
    ax.bar(x - w / 2, paper, w, color=C_PAPER, edgecolor="black", linewidth=0.5, hatch="////", label="Paper (30 MDPs)")
    ax.bar(x + w / 2, mean, w, yerr=std, capsize=2, color=C_OURS, edgecolor="black", linewidth=0.5,
           hatch="..", error_kw={"elinewidth": 0.7, "capthick": 0.7}, label="Ours (5 MDPs, mean $\\pm$ SD, 3 seeds)")
    for xi, (p, m) in enumerate(zip(paper, mean)):  # mark zero-height bars so they are not mistaken for missing data
        if p == 0: ax.text(xi - w / 2, 1.5, "0", ha="center", va="bottom", fontsize=6)
        if m == 0: ax.text(xi + w / 2, 1.5, "0", ha="center", va="bottom", fontsize=6)
    ax.set_title(f"{n:,} preferences", fontsize=8, pad=3)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", linestyle=":", linewidth=0.5); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Near-optimal MDPs (%)")
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="upper center", ncol=1, frameon=False, bbox_to_anchor=(0.55, 1.0))
fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.80))
plt.savefig("fig1.pdf", bbox_inches="tight")
plt.savefig("fig1_grayscale_check.png", dpi=200, bbox_inches="tight")
Image.open("fig1_grayscale_check.png").convert("L").save("fig1_grayscale_check.png")
print("saved fig1.pdf and fig1_grayscale_check.png")
