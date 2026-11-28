"""Draw Fig. 1 of the reproduction report from results/my_results.csv.

Paper value (read from Fig. 3 of Knox et al., AAAI 2024) next to our mean +/- std over 3 seeds,
for each method/condition, at 1,000 and 3,000 noiseless preferences.
Output: fig1.pdf (vector, 3.5 in wide = one IEEE column) and fig1_grayscale_check.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
                     "legend.fontsize": 7.5, "font.family": "serif", "pdf.fonttype": 42, "hatch.linewidth": 0.6})

df = pd.read_csv("results/my_results.csv")
order = [("with_abs", "greedy A*hat"), ("no_abs", "greedy A*hat"),
         ("with_abs", "greedy Q* (r = A*hat)"), ("no_abs", "greedy Q* (r = A*hat)")]
labels = [r"$\hat{A}^*$" + "\nwith abs.", r"$\hat{A}^*$" + "\nno abs.",
          r"$Q^*_{r=\hat{A}^*}$" + "\nwith abs.", r"$Q^*_{r=\hat{A}^*}$" + "\nno abs."]
# Okabe-Ito colourblind-safe colours; hatching keeps the bars distinct in grayscale.
C_PAPER, C_OURS = "#E69F00", "#0072B2"

fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.1), sharey=True)
x = np.arange(len(order)); w = 0.38
for ax, n in zip(axes, [1000, 3000]):
    sub = df[df.num_prefs == n].set_index(["condition", "method"])
    paper = [sub.loc[k, "paper_pct"] for k in order]
    mean = [sub.loc[k, "my_pct_mean"] for k in order]
    std = [sub.loc[k, "my_pct_std"] for k in order]
    ax.bar(x - w / 2, paper, w, color=C_PAPER, edgecolor="black", linewidth=0.5, hatch="////", label="Paper (30 MDPs)")
    ax.bar(x + w / 2, mean, w, yerr=std, capsize=2, color=C_OURS, edgecolor="black", linewidth=0.5,
           hatch="..", error_kw={"elinewidth": 0.7, "capthick": 0.7}, label="Ours (5 MDPs, 3 seeds)")
    ax.set_title(f"{n:,} preferences", fontsize=8, pad=3)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(0, 105); ax.grid(axis="y", linestyle=":", linewidth=0.5); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("MDPs with near-optimal policy (%)")
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.07))
fig.tight_layout(pad=0.3, w_pad=0.6)
plt.savefig("fig1.pdf", bbox_inches="tight")
plt.savefig("fig1_grayscale_check.png", dpi=200, bbox_inches="tight")

# Grayscale check: convert the PNG to luminance and save it for visual inspection.
from PIL import Image
Image.open("fig1_grayscale_check.png").convert("L").save("fig1_grayscale_check.png")
print("saved fig1.pdf and fig1_grayscale_check.png")
