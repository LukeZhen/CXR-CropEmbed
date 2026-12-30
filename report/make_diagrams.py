"""
Method diagrams for the paper / slides / poster (300 dpi PNG) — three draft styles:

  A  framework_overview   five stages left -> right, with real images and tensor shapes
  B  two_stage_and_head   (a) the two-stage pipeline, (b) the attention head layer by layer
  C  experiment_map       research questions -> experiments -> what is compared

    python report/make_diagrams.py        (output: report/figures/diagrams/)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "figures", "diagrams")
os.makedirs(OUT, exist_ok=True)

INK, INK2 = "#0b0b0b", "#52514e"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
T_BLUE, T_ORANGE, T_AQUA, T_GRAY = "#e3effc", "#fdeae1", "#ddf4ea", "#f1f0ec"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})


def box(ax, x, y, w, h, title=None, lines=(), fc=T_GRAY, ec="#c9c8c2", fs=8.6, tfs=10.5, lw=1.2,
        align="center", title_color=INK, pad=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(w, h) * 0.08}",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ty = y + h - pad * 2.2
    if title:
        ax.text(x + w / 2, ty, title, ha="center", va="top", fontsize=tfs, fontweight="bold",
                color=title_color, zorder=3)
        ty -= tfs * 0.0024 + 0.012
    if lines:
        tx = x + w / 2 if align == "center" else x + pad * 1.4
        ax.text(tx, ty, "\n".join(lines), ha=align, va="top", fontsize=fs, color=INK2, zorder=3,
                linespacing=1.45)


def arrow(ax, x1, y1, x2, y2, color=INK2, lw=1.4, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, lw=lw,
                                 color=color, ls=ls, zorder=4, connectionstyle=f"arc3,rad={rad}"))


def image(ax, path, x, y, w, h, crop=None, color=False):
    im = Image.open(path).convert("RGB" if color else "L")
    if crop:
        im = im.crop(crop)
    ax.imshow(np.asarray(im), cmap=None if color else "gray", extent=(x, x + w, y, y + h), zorder=3,
              aspect="auto")


def canvas(w_in, h_in):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, h_in / w_in)
    ax.axis("off")
    return fig, ax


SAMPLE = os.path.join(ROOT, "demo", "demo_samples", "00010568_007.png")
HERO = os.path.join(HERE, "figures", "fig_hero.png")
ATTN = os.path.join(ROOT, "results", "attn", "attn_maps.png")


# ---------------------------------------------------------------------------------------------
# A — framework overview: 5 stages
# ---------------------------------------------------------------------------------------------
def diagram_a():
    fig, ax = canvas(16, 6.4)
    H = 6.4 / 16
    top, bot = H - 0.035, 0.075
    xs = [0.008, 0.205, 0.402, 0.599, 0.796]
    w = 0.188
    stages = [
        ("① Data & split", BLUE, T_BLUE, [
            "NIH ChestX-ray14", "112,120 frontal CXRs", "30,805 patients, 14 labels", "",
            "Official split", "test  25,596 (test_list.txt)", "train 78,235 / val 8,289", "(val split by patient ID)"]),
        ("② Lung crop", BLUE, T_BLUE, [
            "PSPNet lung segmentation", "(torchxrayvision, ChestX-Det)", "",
            "box = left ∪ right lung + 8 %", "padded to a square", "fallback: full image",
            "cached once → boxes.csv"]),
        ("③ Frozen encoder", BLUE, T_BLUE, [
            "RAD-DINO  (DINOv2 ViT-B/14)", "weights frozen, never trained", "",
            "518×518 → CLS + 37×37 patches", "patches avg-pooled to 8×8", "token cache: N × 65 × 768",
            "fp16, 11 GB, built once (2.5 h)"]),
        ("④ Label-query attention head", ORANGE, T_ORANGE, [
            "the only trained part (< 1 M params)", "",
            "14 learned queries, one per label", "cross-attend to the 64 patches", "+ linear skip from CLS",
            "BCE loss · AdamW · cosine LR", "early stop on val AUROC (2.6 min)"]),
        ("⑤ Evaluation", AQUA, T_AQUA, [
            "mean AUROC over 14 labels", "bootstrap 95 % CI", "paired bootstrap vs baselines",
            "3 random seeds", "",
            "external: VinDr-CXR (Vietnam)", "15,000 images, 9 shared labels"]),
    ]
    img_h = 0.115
    for (title, ec, fc, lines), x in zip(stages, xs):
        box(ax, x, bot, w, top - bot, title, lines, fc=fc, ec=ec, fs=9.2, tfs=11.5, lw=1.6)
    # thumbnails along the bottom of stages
    yi = bot + 0.012
    image(ax, SAMPLE, xs[0] + w / 2 - img_h / 2, yi, img_h, img_h)
    image(ax, HERO, xs[1] + w / 2 - img_h / 2, yi, img_h, img_h, color=True)
    # token grid sketch
    gx, gy, gs = xs[2] + w / 2 - img_h / 2, yi, img_h / 8
    rng = np.random.RandomState(1)
    for i in range(8):
        for j in range(8):
            ax.add_patch(plt.Rectangle((gx + i * gs, gy + j * gs), gs * 0.9, gs * 0.9,
                                       fc=plt.cm.Blues(0.25 + 0.6 * rng.rand()), ec="none", zorder=3))
    ax.text(gx + img_h + 0.006, gy + img_h / 2, "8×8\npatch\ntokens", fontsize=7.5, va="center", color=INK2)
    # attention map crop (Cardiomegaly overlay, lower-left panel of attn_maps.png)
    att = Image.open(ATTN)
    wd, ht = att.size
    att = att.crop((int(wd * 0.012), int(ht * 0.53), int(wd * 0.245), int(ht * 0.985)))
    ax.imshow(np.asarray(att), extent=(xs[3] + w / 2 - img_h / 2, xs[3] + w / 2 + img_h / 2, yi, yi + img_h),
              zorder=3, aspect="auto")
    # mini bar chart in evaluation
    bx, by = xs[4] + w / 2 - img_h / 2, yi
    for k, (v, c) in enumerate([(0.808, ORANGE), (0.827, BLUE)]):
        hh = (v - 0.75) / 0.1 * img_h * 0.8
        ax.add_patch(plt.Rectangle((bx + 0.012 + k * 0.045, by), 0.032, hh, fc=c, ec="none", zorder=3))
        ax.text(bx + 0.028 + k * 0.045, by + hh + 0.004, f"{v:.3f}", ha="center", fontsize=7.5, zorder=3)
    ax.text(bx + img_h / 2, by - 0.004, "fine-tune  vs  ours", ha="center", va="top", fontsize=7, color=INK2)
    for x in xs[:-1]:
        arrow(ax, x + w + 0.002, (top + bot) / 2, x + w + 0.015, (top + bot) / 2, lw=2)
    # stage bands
    y0 = 0.035
    for (x1, x2, txt, c) in [(xs[1], xs[2] + w, "OFFLINE — run once per dataset, outputs cached on disk", BLUE),
                             (xs[3], xs[3] + w, "TRAINED — minutes per experiment", ORANGE),
                             (xs[4], xs[4] + w, "test set touched once", AQUA)]:
        ax.plot([x1, x2], [y0 + 0.012, y0 + 0.012], color=c, lw=3, solid_capstyle="round")
        ax.text((x1 + x2) / 2, y0, txt, ha="center", va="top", fontsize=9, color=c, fontweight="bold")
    fig.savefig(os.path.join(OUT, "A_framework_overview.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# B — (a) two-stage pipeline, (b) attention head in detail
# ---------------------------------------------------------------------------------------------
def diagram_b():
    fig, ax = canvas(15, 11)
    H = 11 / 15
    # ---- (a)
    ya, ha = H - 0.27, 0.235
    ax.text(0.005, H - 0.012, "(a)  Two-stage pipeline", fontsize=13, fontweight="bold", va="top")
    ax.add_patch(FancyBboxPatch((0.005, ya - 0.012), 0.60, ha + 0.02, boxstyle="round,pad=0,rounding_size=0.01",
                                fc="none", ec=BLUE, ls="--", lw=1.4))
    ax.text(0.012, ya + ha - 0.005, "Stage I — feature extraction (once, ~2.5 h on a T4)", fontsize=10,
            color=BLUE, fontweight="bold", va="top")
    ax.add_patch(FancyBboxPatch((0.625, ya - 0.012), 0.37, ha + 0.02, boxstyle="round,pad=0,rounding_size=0.01",
                                fc="none", ec=ORANGE, ls="--", lw=1.4))
    ax.text(0.632, ya + ha - 0.005, "Stage II — head training (minutes, repeatable)", fontsize=10,
            color=ORANGE, fontweight="bold", va="top")
    yb, hb = ya + 0.015, 0.155
    image(ax, SAMPLE, 0.018, yb + 0.012, 0.11, 0.13)
    ax.text(0.073, yb, "chest X-ray\n1024×1024", ha="center", va="top", fontsize=8.5, color=INK2)
    box(ax, 0.15, yb, 0.13, hb, "Lung crop", ["PSPNet lung mask", "→ lung box + 8 %", "(optional view)"], T_BLUE, BLUE)
    box(ax, 0.30, yb, 0.15, hb, "Frozen RAD-DINO", ["ViT-B/14, 518 px", "12 transformer blocks", "no gradient"],
        T_BLUE, BLUE)
    box(ax, 0.47, yb, 0.125, hb, "Token cache", ["CLS + 8×8 patches", "N × 65 × 768", "float16 .npy"], T_GRAY)
    box(ax, 0.64, yb, 0.16, hb, "Attention head", ["14 label queries", "cross-attention", "see panel (b)"],
        T_ORANGE, ORANGE)
    box(ax, 0.82, yb, 0.165, hb, "Output", ["14 probabilities", "BCE vs NIH labels", "AUROC on test / VinDr"], T_AQUA, AQUA)
    for x1, x2 in [(0.13, 0.148), (0.282, 0.298), (0.452, 0.468), (0.597, 0.638), (0.802, 0.818)]:
        arrow(ax, x1, yb + hb / 2, x2, yb + hb / 2, lw=1.8)

    # ---- (b)  laid out on a 0.03-0.455 grid, then squeezed into the space below (a)
    ax.text(0.005, ya - 0.045, "(b)  Label-query attention head (the only trained module)", fontsize=13,
            fontweight="bold", va="top")
    k = (ya - 0.09 - 0.02) / (0.455 - 0.03)

    def Y(y):
        return 0.02 + (y - 0.03) * k

    def B(x, y, w, h, *a, **kw):
        box(ax, x, Y(y), w, h * k, *a, **kw)

    def A(x1, y1, x2, y2, **kw):
        arrow(ax, x1, Y(y1), x2, Y(y2), **kw)

    B(0.01, 0.17, 0.11, 0.12, "tokens", ["65 × 768", "(1 CLS + 64", "patches)"], T_GRAY, fs=8.4)
    B(0.145, 0.17, 0.09, 0.12, "LayerNorm", ["over 768"], T_GRAY, fs=8.4)
    A(0.12, 0.23, 0.143, 0.23)
    B(0.27, 0.255, 0.15, 0.105, "64 patch tokens", ["Linear 768 → 256", "+ learned position emb."], T_BLUE, BLUE, fs=8.2)
    B(0.27, 0.06, 0.15, 0.105, "CLS token", ["Dropout 0.1", "Linear 768 → 14"], T_BLUE, BLUE, fs=8.2)
    A(0.235, 0.25, 0.268, 0.31, rad=-0.15)
    A(0.235, 0.21, 0.268, 0.115, rad=0.15)
    B(0.27, 0.385, 0.15, 0.07, "14 label queries", ["learned, 14 × 256"], T_ORANGE, ORANGE, fs=8.2, tfs=9.5)
    B(0.455, 0.25, 0.15, 0.17, "Cross-attention", ["8 heads, d = 256", "Q = label queries", "K = V = patches",
                                                    "→ 14 × 256"], T_ORANGE, ORANGE, fs=8.2)
    A(0.42, 0.31, 0.453, 0.31)
    A(0.42, 0.42, 0.453, 0.385)
    B(0.64, 0.25, 0.12, 0.17, "Add & Norm + FFN", ["256 → 512 → 256", "GELU, residual"], T_ORANGE, ORANGE, fs=8.2,
      tfs=9.5)
    A(0.605, 0.335, 0.638, 0.335)
    B(0.795, 0.25, 0.10, 0.17, "Per-label linear", ["logit_c =", "w_c · h_c + b_c", "14 logits"], T_ORANGE,
      ORANGE, fs=8.2, tfs=9.5)
    A(0.76, 0.335, 0.793, 0.335)
    ax.add_patch(plt.Circle((0.945, Y(0.20)), 0.016, fc="white", ec=INK2, lw=1.3, zorder=3))
    ax.text(0.945, Y(0.20), "+", ha="center", va="center", fontsize=14, zorder=4)
    A(0.895, 0.30, 0.938, 0.215, rad=-0.2)
    A(0.42, 0.112, 0.927, 0.197)
    ax.text(0.60, Y(0.175), "CLS skip: + 14 logits", fontsize=8.5, color=INK2)
    B(0.905, 0.03, 0.085, 0.11, "sigmoid", ["14 probs", "→ BCE loss"], T_AQUA, AQUA, fs=8.2, tfs=9.5)
    A(0.945, 0.182, 0.947, 0.142)
    ax.text(0.455, Y(0.235), "attention weights (14 × 64) = the maps in the results figure", fontsize=8.2,
            color=INK2, va="top")
    fig.savefig(os.path.join(OUT, "B_two_stage_and_head.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# C — experiment map: research questions -> experiments -> comparisons
# ---------------------------------------------------------------------------------------------
def diagram_c():
    fig, ax = canvas(15, 8.2)
    H = 8.2 / 15
    cols = [(0.01, 0.22, "Research question", INK), (0.255, 0.40, "Experiment (notebook)", BLUE),
            (0.68, 0.31, "Compared on NIH official test (+ VinDr)", AQUA)]
    for x, w, t, c in cols:
        ax.text(x + w / 2, H - 0.015, t, ha="center", va="top", fontsize=12.5, fontweight="bold", color=c)
    rows = [
        ("RQ1  Does cropping the lungs help?",
         ["4 frozen encoders × {full, crop, full+crop}", "× {linear, MLP} heads = 24 configs  (01–03)",
          "+ DenseNet-121 fine-tuned on full / crop  (04)"],
         ["crop − full, paired bootstrap", "cosine(full, crop) per encoder  (06)"]),
        ("RQ2  Which frozen encoder is best?",
         ["ImageNet DenseNet · xrv CheXpert DenseNet", "RAD-DINO · BiomedCLIP  (02a–d, 03)"],
         ["same MLP head, same split", "RAD-DINO − BiomedCLIP, paired"]),
        ("RQ3  Frozen + head vs fine-tuning?",
         ["best head vs DenseNet-121 end-to-end", "time to train each  (04, 06)"],
         ["Δ mean AUROC, paired bootstrap", "train time: seconds vs 1.9 h"]),
        ("RQ4  Can the head use patch tokens?",
         ["RAD-DINO patch tokens, 8×8  (10)", "MLP on CLS → MLP on [CLS, mean] → attention head", "3 seeds  (11, 12)"],
         ["each step vs the previous, paired", "attention head vs fine-tune  (+0.018)"]),
        ("RQ5  Does it hold off-site\n         and for another encoder?",
         ["VinDr-CXR, 15k images, 9 labels, no retraining  (07, 12)", "same head on CheXFound ViT-L/16  (13, 14)"],
         ["NIH-9 vs VinDr-9 per model", "CheXFound − RAD-DINO, paired"]),
    ]
    rh, gap = 0.083, 0.012
    y = H - 0.05 - rh
    for q, exp, cmp in rows:
        box(ax, cols[0][0], y, cols[0][1], rh, None, [], T_GRAY)
        ax.text(cols[0][0] + 0.01, y + rh / 2, q, fontsize=10, fontweight="bold", va="center", wrap=True)
        box(ax, cols[1][0], y, cols[1][1], rh, None, [], T_BLUE, BLUE)
        ax.text(cols[1][0] + 0.012, y + rh / 2, "\n".join(exp), fontsize=9, va="center", color=INK2, linespacing=1.4)
        box(ax, cols[2][0], y, cols[2][1], rh, None, [], T_AQUA, AQUA)
        ax.text(cols[2][0] + 0.012, y + rh / 2, "\n".join(cmp), fontsize=9, va="center", color=INK2, linespacing=1.4)
        arrow(ax, cols[0][0] + cols[0][1] + 0.002, y + rh / 2, cols[1][0] - 0.003, y + rh / 2)
        arrow(ax, cols[1][0] + cols[1][1] + 0.002, y + rh / 2, cols[2][0] - 0.003, y + rh / 2)
        y -= rh + gap
    ax.text(0.5, y + rh - 0.01, "Fixed for every experiment: official test split · patient-wise validation · "
            "no NIH-label-trained weights · all choices made on validation · test touched once",
            ha="center", va="top", fontsize=9.5, color=INK2, style="italic")
    fig.savefig(os.path.join(OUT, "C_experiment_map.png"))
    plt.close(fig)


if __name__ == "__main__":
    diagram_a()
    diagram_b()
    diagram_c()
    print("wrote", sorted(os.listdir(OUT)))
