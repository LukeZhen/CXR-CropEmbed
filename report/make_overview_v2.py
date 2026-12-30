"""
Fig. 1 in journal style (two panels, frozen/trainable icons, token strips):
  left  = Stage I, token extraction (frozen, run once)
  right = Stage II, label-query attention head (the only trained module)

    python report/make_overview_v2.py   ->  report/figures/diagrams/fig1_overview_v2.png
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
os.makedirs(OUT, exist_ok=True)
SAMPLES = [os.path.join(ROOT, "demo", "demo_samples", f) for f in
           ["00010568_007.png", "00017405_017.png", "00025707_018.png"]]
HERO = os.path.join(HERE, "figures", "fig_hero.png")

INK, INK2, EDGE = "#1f2328", "#4b5563", "#9aa3ad"
BLUE, BLUE_D = "#5b8fc7", "#2f5f94"           # frozen encoder / patch tokens
ORANGE, ORANGE_D = "#e8873a", "#b4561a"       # CLS token
GREEN, GREEN_D = "#4fa37a", "#2d6e4f"         # label queries
GRAY, GRAY_D = "#8c8f94", "#5f6368"           # trainable head blocks
HEADER = "#e6e7e9"
ICON = FontProperties(family="Segoe UI Emoji")
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})

fig = plt.figure(figsize=(16, 6.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 16)
ax.set_ylim(0, 6.6)
ax.axis("off")


def rbox(x, y, w, h, fc, ec=None, text=None, tc="white", fs=10.5, bold=True, shadow=True, r=0.12, lw=1.2, z=3):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.05, y - 0.05), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc="#00000022", ec="none", zorder=z - 1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc,
                                ec=ec or fc, lw=lw, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs,
                fontweight="bold" if bold else "normal", zorder=z + 1, linespacing=1.3)


def arrow(x1, y1, x2, y2, lw=1.6, color=INK2, rad=0.0, z=6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=lw, color=color,
                                 zorder=z, connectionstyle=f"arc3,rad={rad}"))


def icon(x, y, kind, size=15):
    ax.text(x, y, "❄️" if kind == "frozen" else "\U0001F525", fontproperties=ICON, fontsize=size,
            ha="center", va="center", color="#3b82c4" if kind == "frozen" else "#e4572e", zorder=8)


def header(x, y, text):
    rbox(x, y, len(text) * 0.094 + 0.4, 0.42, HEADER, "#7d8389", text, tc=INK, fs=11.5, shadow=False, r=0.04,
         lw=1.0)


def tokens(x, y, colors, size=0.26, gap=0.05, z=5):
    for i, c in enumerate(colors):
        if c is None:
            ax.text(x + i * (size + gap) + size / 2, y + size / 2, "…", ha="center", va="center", fontsize=11)
            continue
        ax.add_patch(Rectangle((x + i * (size + gap), y), size, size, fc=c, ec="white", lw=0.8, zorder=z))
    return x + len(colors) * (size + gap) - gap


# =========================== Stage I =========================================================
header(0.25, 6.0, "Stage I · Token Extraction (offline, once per dataset)")

# stacked chest X-rays
for k, p in enumerate(SAMPLES[::-1]):
    im = np.asarray(Image.open(p).convert("L").resize((256, 256)))
    off = (2 - k) * 0.18
    ax.add_patch(Rectangle((0.35 + off - 0.03, 2.55 + off - 0.03), 1.56, 1.56, fc="white", ec=EDGE, lw=0.8, zorder=2 + k))
    ax.imshow(im, cmap="gray", extent=(0.35 + off, 1.85 + off, 2.55 + off, 4.05 + off), zorder=2 + k)
ax.text(1.3, 2.3, "Chest X-rays\nNIH ChestX-ray14 / VinDr-CXR", ha="center", va="top", fontsize=9, color=INK2)

# lung crop
arrow(2.3, 3.5, 2.75, 3.5)
rbox(2.8, 3.05, 1.75, 0.9, "#c7d8ec", BLUE_D, "Lung Crop\n(PSPNet)", tc=INK, fs=10.5)
icon(4.42, 3.88, "frozen", 12)
crop = np.asarray(Image.open(HERO).convert("RGB").resize((200, 200)))
ax.imshow(crop, extent=(3.15, 4.2, 1.55, 2.6), zorder=3)
ax.add_patch(Rectangle((3.15, 1.55), 1.05, 1.05, fc="none", ec=EDGE, lw=0.8, zorder=4))
ax.text(3.675, 1.45, "union lung box + 8 %", ha="center", va="top", fontsize=8.5, color=INK2)
arrow(3.675, 3.05, 3.675, 2.65, lw=1.2)

# vision encoder
arrow(4.6, 3.5, 5.05, 3.5)
rbox(5.1, 2.95, 1.75, 1.1, BLUE, BLUE_D, "Vision Encoder\n(RAD-DINO\nViT-B/14)", fs=10.5)
icon(6.7, 3.95, "frozen", 12)
ax.text(5.975, 2.8, "518×518 input\n37×37 patches × 768", ha="center", va="top", fontsize=8.5, color=INK2)

# token grid 8x8 + CLS
arrow(6.9, 3.5, 7.3, 3.5)
gx, gy, gs = 7.45, 2.75, 0.17
rng = np.random.RandomState(3)
for i in range(8):
    for j in range(8):
        ax.add_patch(Rectangle((gx + i * gs, gy + j * gs), gs * 0.92, gs * 0.92,
                               fc=plt.cm.Blues(0.35 + 0.5 * rng.rand()), ec="none", zorder=4))
ax.add_patch(Rectangle((gx + 8 * gs + 0.12, gy + 3.5 * gs), gs * 1.4, gs * 1.4, fc=ORANGE, ec="white", zorder=4))
ax.text(gx + 8 * gs + 0.12 + gs * 0.7, gy + 3.5 * gs + gs * 1.4 + 0.08, "CLS", ha="center", fontsize=8.5,
        color=ORANGE_D, fontweight="bold")
ax.text(gx + 4 * gs, gy + 8 * gs + 0.1, "avg-pool 37×37 → 8×8", ha="center", fontsize=8.5, color=INK2)

# cache cylinder
cx, cy = 7.6, 1.15
arrow(gx + 4 * gs, gy - 0.05, gx + 4 * gs, cy + 0.95, lw=1.2)
ax.add_patch(Rectangle((cx, cy), 1.25, 0.75, fc="#eef1f4", ec=EDGE, zorder=3))
for yy in (cy, cy + 0.75):
    ax.add_patch(matplotlib.patches.Ellipse((cx + 0.625, yy), 1.25, 0.28, fc="#eef1f4", ec=EDGE, zorder=4 if yy > cy else 2))
ax.text(cx + 0.625, cy + 0.33, "Token cache\nN × 65 × 768", ha="center", va="center", fontsize=8.8, zorder=5)
ax.text(cx + 0.625, cy - 0.25, "half precision, reused by every run", ha="center", va="top", fontsize=8.2, color=INK2)

# legend
rbox(0.35, 0.45, 2.3, 1.05, "#fbf3ec", "#e3c9b4", shadow=False, r=0.06)
icon(0.7, 1.18, "frozen", 13)
ax.text(1.0, 1.18, "Frozen", va="center", fontsize=10.5, fontweight="bold")
icon(0.7, 0.78, "trainable", 13)
ax.text(1.0, 0.78, "Trainable", va="center", fontsize=10.5, fontweight="bold")

# divider
ax.plot([9.35, 9.35], [0.3, 6.35], color="#b9bec4", lw=1.2)

# =========================== Stage II ========================================================
header(9.6, 6.0, "Stage II · Label-Query Attention Head (the only trained part)")

# input token strip (bottom)
ax.text(9.65, 0.62, "cached tokens", fontsize=8.5, color=INK2, va="center")
end = tokens(10.75, 0.48, [ORANGE] + [BLUE] * 9 + [None] + [BLUE] * 2)
ax.text(10.88, 0.3, "CLS", ha="center", va="top", fontsize=8, color=ORANGE_D, fontweight="bold")
ax.text((11.06 + end) / 2, 0.3, "64 patch tokens", ha="center", va="top", fontsize=8, color=BLUE_D)

# patch projection
arrow(13.0, 0.8, 13.0, 1.22)
rbox(11.95, 1.25, 2.1, 0.62, GRAY, GRAY_D, "LayerNorm + Linear 768→256\n+ position embedding", fs=8.8)
icon(13.95, 1.78, "trainable", 11)

# label queries
ax.text(9.65, 3.62, "label\nqueries", fontsize=8.5, color=GREEN_D, va="center", fontweight="bold")
tokens(10.25, 3.48, [GREEN] * 6 + [None] + [GREEN] * 2, size=0.24)
ax.text(11.4, 3.3, "q₁ … q₁₄  (14 × 256, learned)", ha="center", va="top", fontsize=8, color=GREEN_D)
icon(10.37, 3.98, "trainable", 11)

# cross attention
rbox(11.95, 2.2, 2.1, 0.75, "#6f7a87", "#4a535e", "Multi-Head\nCross-Attention", fs=10)
icon(13.95, 2.85, "trainable", 11)
arrow(13.0, 1.9, 13.0, 2.18)
ax.text(13.08, 2.03, "K, V", fontsize=8, color=INK2, va="center")
arrow(12.4, 3.45, 12.4, 2.98)
ax.text(12.47, 3.18, "Q", fontsize=8, color=INK2, va="center")
ax.text(13.0, 2.13, "", fontsize=1)
ax.text(14.15, 2.58, "8 heads\nd = 256", fontsize=8, color=INK2, va="center")

# add&norm + ffn + per-label linear
arrow(13.0, 2.97, 13.0, 4.03, rad=0.0)
rbox(11.95, 4.05, 2.1, 0.55, GRAY, GRAY_D, "Add & Norm · FFN", fs=9.5)
icon(13.95, 4.52, "trainable", 11)
arrow(13.0, 4.62, 13.0, 4.9)
rbox(11.95, 4.92, 2.1, 0.55, GRAY, GRAY_D, "Per-label classifier", fs=9.5)
icon(13.95, 5.39, "trainable", 11)

# CLS skip
rbox(9.75, 4.92, 1.6, 0.55, GRAY, GRAY_D, "Linear 768→14", fs=9)
icon(11.25, 5.39, "trainable", 11)
ax.add_patch(FancyArrowPatch((10.88, 0.8), (10.55, 4.9), arrowstyle="-|>", mutation_scale=12, lw=1.3,
                             color=ORANGE_D, zorder=6, connectionstyle="arc3,rad=-0.25"))
ax.text(9.72, 2.7, "CLS skip", fontsize=8.5, color=ORANGE_D, rotation=90, va="center", fontweight="bold")

# sum + sigmoid + output
ax.add_patch(plt.Circle((14.5, 5.2), 0.17, fc="white", ec=INK2, lw=1.3, zorder=6))
ax.text(14.5, 5.2, "+", ha="center", va="center", fontsize=13, zorder=7)
arrow(14.06, 5.2, 14.32, 5.2)
arrow(10.55, 5.48, 14.5, 5.38, rad=-0.22)
arrow(14.68, 5.2, 14.9, 5.2)
rbox(14.92, 4.93, 0.75, 0.55, "#ffffff", INK2, "σ(·)", tc=INK, fs=10, shadow=False)
labels = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
          "Pneumothorax", "…", "Hernia"]
ax.text(15.3, 4.75, "14 probabilities", ha="center", va="top", fontsize=8.8, fontweight="bold")
for k, lab in enumerate(labels):
    ax.text(15.3, 4.45 - k * 0.25, lab, ha="center", va="top", fontsize=7.8, color=INK2)
rbox(14.7, 1.0, 1.2, 0.8, "#fdecea", "#d9534f", "BCE loss\nvs NIH labels", tc=INK, fs=8.8, shadow=False)
arrow(15.3, 1.95, 15.3, 1.83, lw=1.2)

out = os.path.join(OUT, "fig1_overview_v2.png")
fig.savefig(out)
print("wrote", out)
