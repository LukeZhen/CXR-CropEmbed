"""
Builds every figure used by the paper, slides and poster from results/ (400 dpi PNG).

    python report/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
# THEME=default | green (YZU slide template) | navy (YZU poster template); output goes to figures[_THEME]/
THEME = os.environ.get("THEME", "default")
OUT = os.path.join(HERE, "figures" if THEME == "default" else f"figures_{THEME}")
os.makedirs(OUT, exist_ok=True)

# reference palette (dataviz skill): first three categorical slots validate all-pairs
PALETTES = {  # (series 1, series 2, series 3, box tint 1, box tint 2)
    "default": ("#2a78d6", "#eb6834", "#1baf7a", "#cde2fb", "#fbd9c9"),
    "green": ("#12b886", "#2b2f36", "#8ccfb4", "#d9f2e8", "#e3e5e8"),
    "navy": ("#2b4c7e", "#d4a72c", "#6f93c4", "#d6e0f0", "#f6ebcd"),
}
BLUE, ORANGE, AQUA, TINT1, TINT2 = PALETTES[THEME]
GRAY = "#a3a29c"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "axes.linewidth": 1, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


heads = pd.read_csv(os.path.join(RES, "results_heads.txt"))
ft = pd.concat([pd.read_csv(os.path.join(RES, f)) for f in ["results_finetune1.txt", "results_finetune.txt"]])
ext = pd.read_csv(os.path.join(RES, "results_external.txt"))
cos = pd.read_csv(os.path.join(RES, "cosine_full_vs_crop.txt"), index_col=0)
per = pd.read_csv(os.path.join(RES, "per_label_auroc.txt"), index_col=0)

NAMES = {"rad_dino": "RAD-DINO", "biomedclip": "BiomedCLIP", "imagenet_densenet121": "ImageNet DenseNet",
         "xrv_chex": "xrv CheXpert"}


def head_row(bb, view, head):
    return heads[(heads.backbone == bb) & (heads.view == view) & (heads["head"] == head)].iloc[0]


# ---- 1. main results: horizontal bars with CI ---------------------------------------
rows = [
    ("DualCheXNet (Chen et al. 2019)", 0.823, GRAY),
    ("SDFN (Liu et al. 2019)", 0.815, GRAY),
    ("SwinCheX (Taslimi et al. 2022)", 0.810, GRAY),
    ("Fine-tune DenseNet-121 (full)", ft[ft.view == "full"].iloc[0], ORANGE),
    ("Fine-tune DenseNet-121 (crop)", ft[ft.view == "crop"].iloc[0], ORANGE),
    ("Guendel et al. 2018", 0.807, GRAY),
    ("RAD-DINO + MLP (full+crop)", head_row("rad_dino", "full+crop", "mlp"), BLUE),
    ("RAD-DINO + MLP (full)", head_row("rad_dino", "full", "mlp"), BLUE),
    ("Baltruschat et al. 2019", 0.806, GRAY),
    ("BiomedCLIP + MLP (full+crop)", head_row("biomedclip", "full+crop", "mlp"), BLUE),
    ("ImageNet DenseNet + MLP (crop)", head_row("imagenet_densenet121", "crop", "mlp"), BLUE),
    ("Wang et al. 2017", 0.745, GRAY),
    ("xrv CheXpert + MLP (full+crop)", head_row("xrv_chex", "full+crop", "mlp"), BLUE),
]
fig, ax = plt.subplots(figsize=(7.2, 5.4))
y = np.arange(len(rows))[::-1]
for yi, (lab, r, c) in zip(y, rows):
    v = r if isinstance(r, float) else r.mean_auroc
    ax.barh(yi, v - 0.65, left=0.65, height=0.6, color=c, hatch="//" if c == GRAY else None,
            edgecolor="white" if c == GRAY else c, linewidth=0)
    if not isinstance(r, float):
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=INK, lw=1)
    ax.text((v if isinstance(r, float) else max(v, r.ci_high)) + 0.003, yi, f"{v:.3f}", va="center", fontsize=11, color=INK)
ax.set_yticks(y, [r[0] for r in rows])
ax.set_xlim(0.65, 0.84)
ax.set_xlabel("Mean AUROC, NIH official test split (n = 25,596)")
ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Crop-then-Embed (frozen + head)"),
                   Patch(color=ORANGE, label="End-to-end fine-tuning"),
                   Patch(facecolor=GRAY, hatch="//", edgecolor="white", label="Published (same split)")],
          loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=3, fontsize=10.5)
save(fig, "fig_main_results.png")

# ---- 2. crop effect: dumbbell full -> crop per backbone (MLP + linear) --------------
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True)
order = ["imagenet_densenet121", "xrv_chex", "biomedclip", "rad_dino"]
for ax, head in zip(axs, ["linear", "mlp"]):
    for i, bb in enumerate(order):
        f, c = head_row(bb, "full", head).mean_auroc, head_row(bb, "crop", head).mean_auroc
        ax.plot([f, c], [i, i], color=GRID, lw=3, zorder=1)
        ax.scatter(c, i, s=55, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter(f, i, s=130, facecolor="none", edgecolor=BLUE, linewidth=2, zorder=4)
        ax.text(max(f, c) + 0.008, i, "±0.000" if abs(c - f) < 5e-4 else f"{c - f:+.3f}", va="center", fontsize=11, color=INK2)
    ax.set_title(f"{head.upper() if head == 'mlp' else 'Linear'} head", fontsize=12, color=INK)
    ax.set_xlim(0.65, 0.84)
    ax.grid(axis="y", visible=False)
axs[0].set_yticks(range(4), [NAMES[b] for b in order])
fig.supxlabel("Mean AUROC (NIH test)", fontsize=11, color=INK2)
axs[1].scatter([], [], facecolor="none", edgecolor=BLUE, linewidth=2, s=130, label="Full image")
axs[1].scatter([], [], color=ORANGE, s=55, label="Lung crop")
fig.legend(*axs[1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.55, 1.08), ncol=2, fontsize=10.5)
fig.tight_layout()
save(fig, "fig_crop_effect.png")

# ---- 3. cosine similarity full vs crop ----------------------------------------------
order_c = ["rad_dino", "xrv_chex", "biomedclip", "imagenet_densenet121"]
fig, ax = plt.subplots(figsize=(5.2, 2.6))
for i, bb in enumerate(order_c[::-1]):
    m, lo = cos.loc[bb, "50%"], cos.loc[bb, "5%"]
    ax.barh(i, m, height=0.55, color=BLUE)
    ax.plot([lo, m], [i, i], color=INK, lw=1)
    ax.plot([lo, lo], [i - 0.12, i + 0.12], color=INK, lw=1)
    ax.text(m + 0.015, i, f"{m:.3f}", va="center", fontsize=11)
ax.set_yticks(range(4), [NAMES[b] for b in order_c[::-1]])
ax.set_xlim(0, 1.1)
ax.set_xlabel("Cosine(full, crop): median, whisker = 5th pct.")
ax.grid(axis="y", visible=False)
save(fig, "fig_cosine.png")

# ---- 4. external validation: NIH vs VinDr -------------------------------------------
methods = ["rad_dino+mlp (full+crop)", "finetune (full)", "finetune (crop)"]
labels = ["RAD-DINO + MLP\n(full+crop)", "Fine-tune\n(full)", "Fine-tune\n(crop)"]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
x = np.arange(3)
for k, (ds, c) in enumerate([("NIH test", BLUE), ("VinDr-CXR", ORANGE)]):
    for i, m in enumerate(methods):
        r = ext[(ext.method == m) & (ext.dataset == ds)].iloc[0]
        xi = x[i] + (k - 0.5) * 0.32
        ax.bar(xi, r.mean_auroc - 0.7, bottom=0.7, width=0.3, color=c, label=ds if i == 0 else None)
        ax.plot([xi, xi], [r.ci_low, r.ci_high], color=INK, lw=1)
        ax.text(xi, r.ci_high + 0.004, f"{r.mean_auroc:.3f}", ha="center", fontsize=10.5)
ax.set_xticks(x, labels)
ax.set_ylim(0.7, 0.9)
ax.set_ylabel("Mean AUROC, 9 shared classes")
ax.grid(axis="x", visible=False)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10.5, ncol=2)
save(fig, "fig_external.png")

# ---- 5. per-label dumbbell: RAD-DINO head vs fine-tune ------------------------------
p = per.copy()
p.columns = ["head", "ft"]
p = p.assign(d=p["head"] - p["ft"]).sort_values("d")
fig, ax = plt.subplots(figsize=(5.4, 4.6))
for i, (lab, r) in enumerate(p.iterrows()):
    ax.plot([r.ft, r["head"]], [i, i], color=GRID, lw=3, zorder=1)
    ax.scatter(r["head"], i, s=50, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    ax.scatter(r.ft, i, s=120, facecolor="none", edgecolor=ORANGE, linewidth=2, zorder=4)
    ax.text(0.925, i, f"{r.d:+.3f}", va="center", fontsize=10.5, color=INK2)
ax.set_yticks(range(len(p)), [l.replace("_", " ") for l in p.index])
ax.set_xlim(0.66, 0.95)
ax.set_xlabel("AUROC (NIH test)")
ax.grid(axis="y", visible=False)
ax.scatter([], [], color=BLUE, s=50, label="RAD-DINO + MLP")
ax.scatter([], [], facecolor="none", edgecolor=ORANGE, linewidth=2, s=120, label="Fine-tune (full)")
ax.text(0.925, len(p) - 0.2, "head − FT", fontsize=10, color=INK2)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=10.5)
save(fig, "fig_per_label.png")

# ---- 6. cumulative GPU cost vs number of experiments --------------------------------
n = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(5.4, 3.2))
for lab, y0, step, c in [("Fine-tune (1.9 h / run)", 0, 1.9, ORANGE),
                         ("RAD-DINO full + head (2.3 h once)", 2.3, 0, BLUE),
                         ("Crop + RAD-DINO full+crop (8.9 h once)", 8.9, 0, AQUA)]:
    yv = y0 + step * n
    ax.plot(n, yv, color=c, lw=2, solid_capstyle="round", drawstyle="default")
    ax.scatter(n[-1], yv[-1], s=40, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(n[-1] + 0.2, yv[-1], lab, va="center", fontsize=10.5, color=INK)
ax.set_xlim(0.5, 15.8)
ax.set_ylim(0, 21)
ax.set_xticks([1, 2, 4, 6, 8, 10])
ax.set_xlabel("Number of experiments")
ax.set_ylabel("Cumulative GPU hours (T4)")
ax.grid(axis="x", visible=False)
save(fig, "fig_cost.png")

# ---- 7. pipeline diagram ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12.5, 3.3))
ax.set_xlim(-1.5, 101.5); ax.set_ylim(0, 30); ax.axis("off")


def box(x, y, w, h, title, sub, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc=fc, ec="none"))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=12, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=10, color=INK2)


def arrow(x0, y0, x1, y1, label=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.6, label, ha="center", fontsize=9.5, color=INK2)


box(0, 10, 13, 10, "Chest X-ray", "NIH / VinDr PNG", "#f1f0ed")
box(19, 18, 20, 10, "Crop API", "PSPNet lung mask → box\n(once, cached)", TINT1)
box(19, 2, 20, 10, "Full image", "no preprocessing", "#f1f0ed")
box(44.5, 10, 24.5, 10, "Embedding API", "frozen RAD-DINO / BiomedCLIP /\nDenseNet (once, cached .npy)", TINT1)
box(74, 10, 11.5, 10, "Head", "linear / MLP\nseconds", TINT2)
box(89, 10, 11, 10, "14 labels", "AUROC", "#f1f0ed")
arrow(13.5, 16, 18.5, 22); arrow(13.5, 14, 18.5, 8)
arrow(39.5, 23, 44.5, 17); arrow(39.5, 7, 44.5, 13)
arrow(69.5, 15, 73.5, 15)
ax.text(71.5, 2.5, "views:\nfull | crop |\nfull+crop", ha="center", fontsize=9.5, color=INK2)
arrow(85.5, 15, 88.5, 15)
save(fig, "fig_pipeline.png")

# ---- 8. crop examples (lung boxes from LungCropper on 512 px sample CXRs) --------------
# boxes = output of LungCropper.boxes_for on CheXFound/notebooks/images (2026-10-21 local check)
SAMPLES = {"Atelectasis": (22, 85, 443, 420), "Cardiomegaly": (111, 85, 482, 373),
           "Consolidation": (51, 26, 472, 376), "Edema": (54, 27, 431, 384),
           "Pleural Effusion": (16, 48, 490, 384)}
IMG_DIR = os.path.join(HERE, "..", "..", "CheXFound", "notebooks", "images")


def crop_panel(ax, name, box):
    from matplotlib.patches import Rectangle
    ax.imshow(plt.imread(os.path.join(IMG_DIR, name + ".jpg")), cmap="gray")
    x0, y0, x1, y1 = box
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#3fdc8c", lw=2.5))
    ax.set_axis_off()


fig, axs = plt.subplots(2, 2, figsize=(6, 6))
for ax, name in zip(axs.flat, ["Atelectasis", "Consolidation", "Edema", "Pleural Effusion"]):
    crop_panel(ax, name, SAMPLES[name])
fig.subplots_adjust(wspace=0.04, hspace=0.04)
save(fig, "fig_crop_grid.png")

fig, ax = plt.subplots(figsize=(5, 5))
crop_panel(ax, "Cardiomegaly", SAMPLES["Cardiomegaly"])
save(fig, "fig_hero.png")

fig, axs = plt.subplots(1, 5, figsize=(12, 2.5))
for ax, (name, box) in zip(axs, SAMPLES.items()):
    crop_panel(ax, name, box)
fig.subplots_adjust(wspace=0.04)
save(fig, "fig_crop_row.png")

# ---- 9. one row of VinDr samples (top half of the 07 QC grid) -----------------------
qc = plt.imread(os.path.join(RES, "vindr_qc.png"))
fig, ax = plt.subplots(figsize=(12, 12 * (qc.shape[0] / 2) / qc.shape[1]))
ax.imshow(qc[: qc.shape[0] // 2]); ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "fig_vindr_row.png")
