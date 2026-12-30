"""Builds assets/results_overview.png for the README: mean AUROC of the three key models on the
NIH official test split (14 labels) and on external VinDr-CXR (9 shared labels).

Numbers come from the result files in results/ (03/06/07: fine-tune and RAD-DINO + MLP;
12: RAD-DINO + attention head, mean of 3 seeds). Update VALUES when new runs land.

    python assets/make_readme_figure.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

GROUPS = ["NIH ChestX-ray14\nofficial test (14 labels)", "VinDr-CXR, Vietnam\nexternal (9 shared labels)"]
VALUES = {  # model -> (NIH, VinDr)
    "DenseNet-121 fine-tuned (1.9 h / run)": (0.808, 0.873),
    "RAD-DINO frozen + MLP head (CLS token)": (0.802, 0.878),
    "RAD-DINO frozen + attention head (ours)": (0.827, 0.906),
}
COLORS = ["#eb6834", "#1baf7a", "#2a78d6"]  # reference categorical slots 2, 3, 1 (first three validate all-pairs)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)
x = np.arange(len(GROUPS))
w = 0.25
for i, ((name, vals), c) in enumerate(zip(VALUES.items(), COLORS)):
    pos = x + (i - 1) * (w + 0.02)
    bars = ax.bar(pos, vals, w, color=c, label=name, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom",
                fontsize=9, color=INK, fontweight="bold" if i == 2 else "normal")
ax.set_xticks(x, GROUPS, fontsize=10, color=INK)
ax.set_ylim(0.75, 0.93)
ax.set_ylabel("Mean AUROC", color=INK2)
ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(INK2)
ax.tick_params(axis="y", colors=INK2, length=0)
ax.tick_params(axis="x", length=0)
ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
ax.set_title("Frozen encoder + attention head beats end-to-end fine-tuning, and the gap grows off-site",
             fontsize=11, color=INK, loc="left", pad=12)
fig.text(0.01, 0.01, "y-axis starts at 0.75. Attention head: mean of 3 seeds (std ≤ 0.003). "
         "Attention head vs fine-tuning on NIH: +0.018, paired bootstrap p < 0.001.",
         fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = os.path.join(HERE, "results_overview.png")
fig.savefig(out, facecolor=SURFACE)
print("wrote", out)
