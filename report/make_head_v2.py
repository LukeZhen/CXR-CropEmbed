"""
Fig. 2 in journal style: the label-query attention head with token strips, the 14×64 attention
matrix, per-label attention maps on real images and the probability read-out.

    python report/make_head_v2.py   ->  report/figures/diagrams/fig2_head_v2.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "figures", "diagrams")
ATTN = os.path.join(ROOT, "results", "attn", "attn_maps.png")

INK, INK2, EDGE = "#1f2328", "#4b5563", "#9aa3ad"
BLUE, BLUE_D = "#5b8fc7", "#2f5f94"
ORANGE, ORANGE_D = "#e8873a", "#b4561a"
GREEN, GREEN_D = "#4fa37a", "#2d6e4f"
GRAY, GRAY_D = "#8c8f94", "#5f6368"
HEADER = "#e6e7e9"
ICON = FontProperties(family="Segoe UI Emoji")
LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
          "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural thick.", "Hernia"]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})

fig = plt.figure(figsize=(17 * 0.85, 8.2 * 0.85))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 17)
ax.set_ylim(0, 8.2)
ax.axis("off")


def rbox(x, y, w, h, fc, ec=None, text=None, tc="white", fs=10.5, bold=True, shadow=True, r=0.12, lw=1.2, z=3):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.05, y - 0.05), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc="#00000022", ec="none", zorder=z - 1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc,
                                lw=lw, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs,
                fontweight="bold" if bold else "normal", zorder=z + 1, linespacing=1.3)


def arrow(x1, y1, x2, y2, lw=1.6, color=INK2, rad=0.0, z=6, ms=13):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 zorder=z, connectionstyle=f"arc3,rad={rad}"))


def fire(x, y, size=11):
    ax.text(x, y, "\U0001F525", fontproperties=ICON, fontsize=size, ha="center", va="center", color="#e4572e",
            zorder=8)


def header(x, y, text, w):
    rbox(x, y, w, 0.42, HEADER, "#7d8389", text, tc=INK, fs=11.5, shadow=False, r=0.04, lw=1.0)


def strip(x, y, colors, size=0.2, gap=0.035, vertical=False, z=5):
    for i, c in enumerate(colors):
        xx, yy = (x, y - i * (size + gap)) if vertical else (x + i * (size + gap), y)
        if c is None:
            ax.text(xx + size / 2, yy + size / 2, "⋮" if vertical else "…", ha="center", va="center", fontsize=10)
            continue
        ax.add_patch(Rectangle((xx, yy), size, size, fc=c, ec="white", lw=0.7, zorder=z))


header(0.2, 7.6, "Label-Query Attention (LQA) Head  ·  the only trained module  ·  0.76 M parameters", 9.6)

# ---------------- input: cached tokens ---------------------------------------------------------
ax.text(1.35, 7.05, "cached tokens  T ∈ ℝ⁶⁵ˣ⁷⁶⁸", ha="center", fontsize=9.5, fontweight="bold")
gx, gy, gs = 0.35, 4.75, 0.25
rng = np.random.RandomState(5)
for i in range(8):
    for j in range(8):
        ax.add_patch(Rectangle((gx + i * gs, gy + j * gs), gs * 0.9, gs * 0.9,
                               fc=plt.cm.Blues(0.3 + 0.55 * rng.rand()), ec="none", zorder=4))
ax.text(gx + 4 * gs, gy - 0.12, "64 patch tokens (8×8)", ha="center", va="top", fontsize=8.5, color=BLUE_D)
ax.add_patch(Rectangle((0.95, 3.75), 0.42, 0.42, fc=ORANGE, ec="white", zorder=4))
ax.text(1.16, 3.62, "CLS token", ha="center", va="top", fontsize=8.5, color=ORANGE_D, fontweight="bold")

# ---------------- projection ------------------------------------------------------------------
arrow(2.45, 5.75, 2.9, 5.75)
rbox(2.95, 5.2, 1.65, 1.1, GRAY, GRAY_D, "LayerNorm\nLinear 768→256\n+ pos. embedding", fs=8.8)
fire(4.5, 6.22)
arrow(4.65, 5.75, 5.05, 5.75)
# K, V strips (two rows of 32 cells, abbreviated)
ax.text(5.95, 6.45, "K = V  (64 × 256)", ha="center", fontsize=9, color=BLUE_D, fontweight="bold")
strip(5.1, 5.95, [BLUE] * 7 + [None] + [BLUE] * 2, size=0.17, gap=0.03)
strip(5.1, 5.55, [BLUE] * 7 + [None] + [BLUE] * 2, size=0.17, gap=0.03)

# ---------------- label queries ---------------------------------------------------------------
ax.text(5.95, 4.8, "label queries  Q  (14 × 256)", ha="center", fontsize=9, color=GREEN_D, fontweight="bold")
strip(5.1, 4.35, [GREEN] * 9 + [None], size=0.17, gap=0.03)
fire(7.25, 4.45)
ax.text(5.95, 4.15, "one learned query per finding", ha="center", va="top", fontsize=8, color=INK2)

# ---------------- cross-attention with matrix -------------------------------------------------
arrow(7.15, 5.75, 7.65, 5.55, rad=-0.1)
arrow(7.15, 4.45, 7.65, 4.75, rad=0.1)
rbox(7.7, 3.55, 3.05, 3.15, "#6f7a87", "#4a535e", None)
fire(10.62, 6.6)
ax.text(9.22, 6.42, "Multi-Head Cross-Attention", ha="center", fontsize=10.5, color="white", fontweight="bold",
        zorder=6)
ax.text(9.22, 6.12, "8 heads · softmax(QKᵀ/√dₖ)V", ha="center", fontsize=8.5, color="#e8ecf0", zorder=6)
# attention matrix 14 x 64 (illustrative): each row peaks on a few patches
mx, my, mw, mh = 7.95, 3.8, 2.55, 2.1
att = np.zeros((14, 64))
for r in range(14):
    centres = rng.choice(64, 2, replace=False)
    for cc in centres:
        att[r] += np.exp(-((np.arange(64) - cc) ** 2) / (2 * 2.0 ** 2))
    att[r] += 0.05 * rng.rand(64)
    att[r] /= att[r].max()
ax.imshow(att, cmap="magma", extent=(mx, mx + mw, my, my + mh), zorder=6, aspect="auto",
          interpolation="nearest")
ax.add_patch(Rectangle((mx, my), mw, mh, fc="none", ec="white", lw=1.0, zorder=7))
ax.text(mx + mw / 2, my - 0.06, "attention A ∈ ℝ¹⁴ˣ⁶⁴  (findings × patches)", ha="center", va="top",
        fontsize=7.8, color="white", zorder=7)

# ---------------- add&norm / ffn / per-label classifiers ----------------------------------------
arrow(10.8, 5.1, 11.2, 5.1)
rbox(11.25, 5.55, 1.55, 0.75, GRAY, GRAY_D, "Add & Norm", fs=9.5)
fire(12.68, 6.22)
rbox(11.25, 4.35, 1.55, 0.75, GRAY, GRAY_D, "FFN\n256→512→256", fs=9)
fire(12.68, 5.02)
arrow(12.02, 5.53, 12.02, 5.13, lw=1.3)
arrow(12.85, 4.72, 13.25, 4.72)
# 14 tiny per-label classifiers
for k in range(14):
    yy = 6.45 - k * 0.185
    ax.add_patch(FancyBboxPatch((13.3, yy), 0.42, 0.14, boxstyle="round,pad=0,rounding_size=0.03",
                                fc=GRAY, ec=GRAY_D, lw=0.6, zorder=5))
ax.text(13.51, 6.75, "14 per-label\nclassifiers", ha="center", fontsize=8.3, fontweight="bold")
fire(13.95, 6.55, 10)

# CLS skip path
rbox(2.55, 3.62, 1.65, 0.55, GRAY, GRAY_D, "Linear 768→14", fs=9)
fire(4.1, 4.1, 10)
arrow(1.4, 3.96, 2.52, 3.9)
ax.add_patch(FancyArrowPatch((4.23, 3.88), (14.1, 3.9), arrowstyle="-|>", mutation_scale=12, lw=1.4,
                             color=ORANGE_D, zorder=4, connectionstyle="arc3,rad=0.12"))
ax.text(5.6, 3.25, "CLS skip path: global estimate", ha="center", fontsize=8.5, color=ORANGE_D, fontweight="bold")

# sum + sigmoid + probability bars
ax.add_patch(plt.Circle((14.25, 4.72), 0.17, fc="white", ec=INK2, lw=1.3, zorder=6))
ax.text(14.25, 4.72, "+", ha="center", va="center", fontsize=13, zorder=7)
arrow(13.75, 5.25, 14.12, 4.85, rad=0.2)
arrow(14.25, 4.0, 14.25, 4.53, lw=1.3, color=ORANGE_D)
arrow(14.43, 4.72, 14.75, 4.72)
ax.text(14.92, 4.72, "σ", ha="center", va="center", fontsize=14, fontweight="bold")
probs = [0.12, 0.94, 0.71, 0.33, 0.08, 0.05, 0.06, 0.03, 0.17, 0.22, 0.04, 0.03, 0.09, 0.01]
ax.text(16.05, 7.05, "p ∈ [0, 1]¹⁴", ha="center", fontsize=9.5, fontweight="bold")
for k, (lab, pv) in enumerate(zip(LABELS, probs)):
    yy = 6.62 - k * 0.235
    ax.text(15.95, yy + 0.08, lab, ha="right", va="center", fontsize=7.4, color=INK2)
    ax.add_patch(Rectangle((16.02, yy), 0.9, 0.15, fc="#eef1f4", ec="none", zorder=4))
    ax.add_patch(Rectangle((16.02, yy), 0.9 * pv, 0.15, fc=BLUE if pv < 0.5 else "#d9534f", ec="none", zorder=5))
arrow(15.1, 4.72, 15.3, 4.72, lw=1.2)
ax.text(16.47, 3.25, "illustrative output", ha="center", fontsize=7.5, color=INK2, style="italic")

# ---------------- bottom: per-label attention maps on real test images -------------------------
ax.plot([0.2, 16.95], [2.85, 2.85], color="#c9cdd2", lw=1.0)
header(0.2, 2.25, "Per-finding attention maps (mean over heads, 8×8 → image)", 7.1)
a = Image.open(ATTN)
w, h = a.size
names = ["Cardiomegaly", "Effusion", "Pneumothorax", "Mass"]
x0 = 7.6
for k, nm in enumerate(names):
    crop = a.crop((int(w * (0.012 + 0.247 * k)), int(h * 0.535), int(w * (0.243 + 0.247 * k)), int(h * 0.985)))
    xx = x0 + k * 2.35
    ax.imshow(np.asarray(crop), extent=(xx, xx + 2.05, 0.15, 2.2), zorder=4, aspect="auto")
    ax.add_patch(Rectangle((xx, 0.15), 2.05, 2.05, fc="none", ec=EDGE, lw=0.8, zorder=5))
    ax.text(xx + 1.02, 2.3, f"q: {nm}", ha="center", fontsize=9, fontweight="bold", color=GREEN_D)
ax.add_patch(FancyArrowPatch((9.2, 3.75), (8.6, 2.5), arrowstyle="-|>", mutation_scale=12, lw=1.2, color=INK2,
                             ls="--", zorder=6, connectionstyle="arc3,rad=0.15"))
ax.text(0.35, 1.55, "Each row of A shows where the query of one finding\npooled its evidence: the heart for Cardiomegaly, the\ncostophrenic angle for Effusion and the hila for Mass.\n"
        "The maps are coarse (8×8) and qualitative. They are\nnot lesion segmentations.", fontsize=8.8, va="top", color=INK2, linespacing=1.45)

out = os.path.join(OUT, "fig2_head_v2.png")
fig.savefig(out)
print("wrote", out)
