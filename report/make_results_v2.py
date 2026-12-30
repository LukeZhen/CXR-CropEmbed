"""
Three-panel results figure for paper v2 (report/figures/fig_results_v2.png):
  (a) NIH official test mAUROC for every model family, with 95% CI / seed std
  (b) NIH (9 shared findings) -> VinDr-CXR for the same models (dumbbells)
  (c) head ablation on two frozen encoders, fine-tuning as reference line
Numbers are the measured results in results/ (03/06/07, 11, 12, 14).

    python report/make_results_v2.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8d8c86"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})

fig, axs = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.35, 1, 1]})

# (a) NIH, all model families ------------------------------------------------------------------
rows = [  # name, value, low, high, colour
    ("CheXpert DenseNet + MLP", 0.711, 0.705, 0.716, AQUA),
    ("ImageNet DenseNet + MLP", 0.747, 0.742, 0.752, AQUA),
    ("BiomedCLIP + MLP", 0.756, 0.751, 0.761, AQUA),
    ("RAD-DINO + MLP (CLS)", 0.802, 0.797, 0.807, AQUA),
    ("DenseNet-121 fine-tuned", 0.808, 0.804, 0.812, ORANGE),
    ("CheXFound + LQA", 0.818, 0.817, 0.819, BLUE),
    ("RAD-DINO + LQA", 0.827, 0.826, 0.828, BLUE),
    ("Ensemble: two frozen LQA", 0.834, 0.833, 0.835, GRAY),
]
ax = axs[0]
y = np.arange(len(rows))
for k, (n, v, lo, hi, col) in enumerate(rows):
    ax.barh(k, v - 0.69, left=0.69, height=0.62, color=col, zorder=3)
    ax.errorbar(v, k, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5, zorder=4)
    ax.text(hi + 0.002, k, f"{v:.3f}", va="center", fontsize=9, color=INK,
            fontweight="bold" if n == "RAD-DINO + LQA" else "normal")
ax.set_yticks(y, [r[0] for r in rows], fontsize=9.5)
ax.set_xlim(0.69, 0.85)
ax.axvline(0.808, color=ORANGE, ls="--", lw=1, zorder=2)
ax.set_xlabel("mean AUROC, NIH official test (14 findings)")
ax.set_title("(a)  Frozen encoder + LQA head vs. fine-tuning", loc="left", fontsize=11.5, fontweight="bold")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (AQUA, ORANGE, BLUE, GRAY)]
ax.legend(handles, ["frozen + MLP on CLS", "end-to-end fine-tuning", "frozen + LQA head", "ensemble"],
          loc="lower right", fontsize=8.5, frameon=False)

# (b) NIH-9 -> VinDr-9 -------------------------------------------------------------------------
ax = axs[1]
dumb = [("DenseNet-121 fine-tuned", 0.794, 0.873, ORANGE),
        ("RAD-DINO + MLP (CLS)", 0.795, 0.878, AQUA),
        ("CheXFound + LQA", 0.803, 0.890, BLUE),
        ("RAD-DINO + LQA", 0.813, 0.906, BLUE),
        ("Ensemble: two frozen LQA", 0.820, 0.915, GRAY)]
for k, (n, a, b, col) in enumerate(dumb):
    ax.plot([a, b], [k, k], color=col, lw=2.2, alpha=0.45, zorder=2)
    ax.scatter([a], [k], s=46, facecolor="white", edgecolor=col, linewidth=2, zorder=3)
    ax.scatter([b], [k], s=56, color=col, zorder=3)
    ax.text(b + 0.004, k, f"{b:.3f}", va="center", fontsize=9, fontweight="bold" if n == "RAD-DINO + LQA" else "normal")
ax.set_yticks(range(len(dumb)), [d[0] for d in dumb], fontsize=9.5)
ax.set_xlim(0.78, 0.94)
ax.set_xlabel("mean AUROC, 9 shared findings")
ax.set_title("(b)  External validation: NIH (○) → VinDr-CXR (●)", loc="left", fontsize=11.5, fontweight="bold")
ax.text(0.935, 0.55, "trained on NIH only,\napplied unchanged", fontsize=8.5, color=INK2, ha="right",
        va="center", style="italic")

# (c) head ablation on two encoders -------------------------------------------------------------
ax = axs[2]
heads = ["MLP on CLS", "MLP on CLS\n+ mean patch", "LQA head"]
rd, cf = [0.801, 0.815, 0.827], [0.790, 0.803, 0.818]
x = np.arange(3)
w = 0.36
b1 = ax.bar(x - w / 2 - 0.01, np.array(rd) - 0.77, w, bottom=0.77, color=BLUE, label="RAD-DINO (ViT-B/14)", zorder=3)
b2 = ax.bar(x + w / 2 + 0.01, np.array(cf) - 0.77, w, bottom=0.77, color=AQUA, label="CheXFound (ViT-L/16)", zorder=3)
for bars, vals in ((b1, rd), (b2, cf)):
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0012, f"{v:.3f}", ha="center", fontsize=8.5)
ax.axhline(0.808, color=ORANGE, ls="--", lw=1.2, zorder=2)
ax.text(-0.55, 0.8088, "fine-tuning 0.808", fontsize=8.5, color=ORANGE, ha="left", va="bottom")
ax.annotate("", xy=(2 - w / 2 - 0.01, 0.8305), xytext=(0 - w / 2 - 0.01, 0.8045),
            arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2, connectionstyle="arc3,rad=-0.25"))
ax.text(0.55, 0.829, "+0.025", fontsize=10, fontweight="bold", color=BLUE)
ax.set_xticks(x, heads, fontsize=9.5)
ax.set_ylim(0.77, 0.84)
ax.set_ylabel("mean AUROC, NIH test")
ax.set_title("(c)  Same tokens, different heads", loc="left", fontsize=11.5, fontweight="bold")
ax.legend(loc="upper left", fontsize=8.5, frameon=False)

for a in axs:
    a.grid(True, axis="x" if a is not axs[2] else "y", color=GRID, lw=0.8, zorder=0)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(length=0)
fig.tight_layout(w_pad=2.5)
out = os.path.join(HERE, "figures", "fig_results_v2.png")
fig.savefig(out)
print("wrote", out)
