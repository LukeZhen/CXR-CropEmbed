"""
Extra figures for paper v2 (400 dpi PNG, report/figures/):
  fig_head_detail.png      the attention head layer by layer (panel (b) of diagrams/B_two_stage_and_head.png)
  fig_per_label_v2.png     per-label AUROC on NIH: fine-tune vs RAD-DINO attn vs CheXFound attn (dot plot)
  fig_shortcut_ptx.png     CheXFound's Pneumothorax query on a chest-drain image (from attn_maps_chexfound.png)

    python report/make_figures_v2.py   (after report/make_diagrams.py)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "figures")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# 1) head detail = lower panel of diagram B, without its "(b)" title line
b = Image.open(os.path.join(FIG, "diagrams", "B_two_stage_and_head.png"))
w, h = b.size
b.crop((0, int(h * 0.47), w, h)).save(os.path.join(FIG, "fig_head_detail.png"), dpi=(300, 300))
print("wrote fig_head_detail.png")

# 2) per-label dot plot
per = pd.read_csv(os.path.join(RES, "chexfound", "per_label_auroc_chexfound.csv"), index_col=0)
per = per.drop(index="mean", errors="ignore")
order = per["rad_dino+attn s0"].sort_values().index
series = [("finetune (full)", "DenseNet-121 fine-tuned", ORANGE, "o"),
          ("chexfound+attn s0", "CheXFound + attention head", AQUA, "s"),
          ("rad_dino+attn s0", "RAD-DINO + attention head", BLUE, "D")]
fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=400)
for k, lab in enumerate(order):
    vals = [per.loc[lab, c] for c, *_ in series]
    ax.plot([min(vals), max(vals)], [k, k], color=GRID, lw=2, zorder=1)
for c, name, col, m in series:
    ax.scatter(per.loc[order, c], range(len(order)), s=34, color=col, marker=m, label=name, zorder=3,
               edgecolor="white", linewidth=0.6)
ax.set_yticks(range(len(order)), [o.replace("_", " ") for o in order], fontsize=9, color=INK)
ax.set_xlabel("AUROC on NIH official test set", color=INK2, fontsize=9)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(INK2)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=INK2, labelsize=8.5)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_per_label_v2.png"), facecolor="white")
plt.close(fig)
print("wrote fig_per_label_v2.png")

# 3) shortcut example: third column (Pneumothorax) of the CheXFound attention-map grid
a = Image.open(os.path.join(RES, "chexfound", "attn_maps_chexfound.png"))
w, h = a.size
a.crop((int(w * 0.505), 0, int(w * 0.745), h)).save(os.path.join(FIG, "fig_shortcut_ptx.png"), dpi=(300, 300))
print("wrote fig_shortcut_ptx.png")
