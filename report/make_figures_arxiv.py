"""
Extra figures for the arXiv-style paper (400 dpi PNG, report/figures/arxiv/):
  fig_data.png         NIH sample radiographs + label frequencies of NIH ChestX-ray14 and VinDr-CXR
  fig_protocol.png     evaluation protocol: patient-wise split, 3 seeds, bootstrap, external VinDr-CXR test
  fig_attn14.png       all 14 label queries of the trained RAD-DINO LQA head on four NIH test images (computed here)
  fig_detection.png    findings detected by the head on four further test images, with their attention regions
  fig_vindr_label.png  per-finding AUROC on VinDr-CXR (fine-tune vs CheXFound LQA vs RAD-DINO LQA)
  fig_seeds.png        seed-to-seed stability on NIH and VinDr-CXR
  fig_agreement.png    rank agreement between models' test predictions (why ensembles help)

    set HF_HUB_OFFLINE=1 && python report/make_figures_arxiv.py   (xray_env; needs results/ and HF cache of rad-dino)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(HERE, "figures", "arxiv")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "src"))

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, PURPLE, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#7b5cd6", "#9a9893"
LIGHT = {"blue": "#e8f1fc", "orange": "#fdeee6", "aqua": "#e6f6ef", "gray": "#f3f2ef", "purple": "#efeafb"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------------------------
# 1) data figure
NIH_COUNTS = {  # positives over all 112,120 NIH images (official Data_Entry_2017)
    "Infiltration": 19894, "Effusion": 13317, "Atelectasis": 11559, "Nodule": 6331, "Mass": 5782,
    "Pneumothorax": 5302, "Consolidation": 4667, "Pleural thickening": 3385, "Cardiomegaly": 2776,
    "Emphysema": 2516, "Edema": 2303, "Fibrosis": 1686, "Pneumonia": 1431, "Hernia": 227}
VINDR_COUNTS = {"Cardiomegaly": 1817, "Pulmonary fibrosis": 1017, "Pleural thickening": 882,
                "Pleural effusion": 634, "Nodule/Mass": 405, "Infiltration": 245, "Consolidation": 121,
                "Atelectasis": 62, "Pneumothorax": 58}
samples = pd.read_csv(os.path.join(RES, "demo_samples", "samples.csv"))
show = samples.iloc[[0, 2, 3, 4, 6, 8]]

fig = plt.figure(figsize=(12, 6.4))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.25], hspace=0.28, wspace=0.08)
for k, (_, r) in enumerate(show.iterrows()):
    ax = fig.add_subplot(gs[0, k])
    ax.imshow(Image.open(os.path.join(RES, "demo_samples", r["image"])).convert("L"), cmap="gray")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_title(r["nih_labels"].replace("_", " ").replace("|", "\n"), fontsize=8, color=INK, pad=3)
fig.text(0.125, 0.93, "(a) NIH ChestX-ray14 test images and their report-mined labels", fontsize=10,
         fontweight="bold")
ax = fig.add_subplot(gs[1, :3])
names = list(NIH_COUNTS)[::-1]
ax.barh(names, [NIH_COUNTS[n] for n in names], color=BLUE, height=0.7)
for i, n in enumerate(names):
    ax.text(NIH_COUNTS[n] + 250, i, f"{NIH_COUNTS[n]:,}", va="center", fontsize=7.5, color=INK2)
ax.set_xlabel("positive images (of 112,120)")
ax.set_title("(b) NIH ChestX-ray14: 14 findings, multi-label", loc="left", fontsize=10, fontweight="bold")
ax.set_xlim(0, 23500)
clean(ax)
ax = fig.add_subplot(gs[1, 3:])
names = list(VINDR_COUNTS)[::-1]
ax.barh(names, [VINDR_COUNTS[n] for n in names], color=ORANGE, height=0.7)
for i, n in enumerate(names):
    ax.text(VINDR_COUNTS[n] + 25, i, f"{VINDR_COUNTS[n]:,}", va="center", fontsize=7.5, color=INK2)
ax.set_xlabel("positive images (of 15,000; ≥ 2 of 3 radiologists)")
ax.set_title("(c) VinDr-CXR: 9 findings shared with NIH", loc="left", fontsize=10, fontweight="bold")
ax.set_xlim(0, 2150)
ax.yaxis.tick_right()
clean(ax)
save(fig, "fig_data.png")


# ---------------------------------------------------------------------------------------------
# 2) evaluation protocol
def box(ax, x, y, w, h, title, body, fc, ec, tsize=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=8.3, color=INK2, linespacing=1.35)


def arr(ax, x0, y0, x1, y1, color=INK2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=13, lw=1.3, color=color,
                                 linestyle=ls))


fig, ax = plt.subplots(figsize=(13, 5.2))
ax.set_xlim(0, 19.5), ax.set_ylim(0, 7.6), ax.axis("off")
box(ax, 0.1, 4.3, 3.2, 2.9, "NIH ChestX-ray14", "112,120 images\n30,805 patients\n14 labels (report-mined)",
    LIGHT["blue"], BLUE)
box(ax, 4.2, 5.55, 3.4, 1.75, "Train · 78,235", "fit the heads /\nfine-tune DenseNet", LIGHT["gray"], GRAY, 9.5)
box(ax, 4.2, 3.55, 3.4, 1.75, "Validation · 8,289", "early stopping,\nensemble weight w", LIGHT["gray"], GRAY, 9.5)
box(ax, 4.2, 1.55, 3.4, 1.75, "Official test · 25,596", "test_list.txt,\nused once per model", LIGHT["gray"], GRAY,
    9.5)
ax.text(5.9, 1.15, "split by patient ID, no patient in two sets", ha="center", fontsize=8, color=INK2,
        style="italic")
for y in (6.4, 4.4, 2.4):
    arr(ax, 3.3, 5.75, 4.18, y)
box(ax, 8.6, 3.55, 3.5, 3.75, "3 seeds × each model", "seed 0, 1, 2 for the\nLQA heads\n\npredict on NIH test\nand on VinDr-CXR\n\nreport mean ± std",
    LIGHT["aqua"], AQUA)
arr(ax, 7.6, 6.4, 8.58, 5.9), arr(ax, 7.6, 4.4, 8.58, 4.7)
box(ax, 13.1, 3.55, 3.2, 3.75, "Bootstrap", "1,000 resamples of\nthe test images\n\n95% CI of mAUROC\npaired test A − B",
    LIGHT["purple"], PURPLE)
arr(ax, 12.1, 5.4, 13.08, 5.4)
arr(ax, 7.6, 2.4, 8.58, 3.8)
box(ax, 8.6, 0.1, 3.5, 2.6, "VinDr-CXR", "15,000 images, 2 hospitals\n(Hanoi), 3 radiologists\n9 shared findings",
    LIGHT["orange"], ORANGE)
box(ax, 13.1, 0.1, 3.2, 2.6, "Label mapping", "NIH 14 → VinDr 9\nNodule/Mass =\nmax(Nodule, Mass)", LIGHT["gray"],
    GRAY)
arr(ax, 12.1, 1.4, 13.08, 1.4)
arr(ax, 16.3, 1.4, 17.2, 3.4)
arr(ax, 16.3, 5.4, 17.2, 4.6)
ax.add_patch(FancyBboxPatch((17.25, 3.1), 2.15, 2.0, boxstyle="round,pad=0.02,rounding_size=0.12", fc=INK, ec=INK))
ax.text(18.32, 4.1, "mAUROC\nNIH-14 · NIH-9\nVinDr-9", ha="center", va="center", fontsize=9.5, color="white",
        fontweight="bold", linespacing=1.4)
ax.text(10.55, 3.1, "no retraining,\nno recalibration", ha="left", va="center", fontsize=8, color=ORANGE, style="italic")
arr(ax, 10.35, 3.53, 10.35, 2.72, ORANGE, ls="--")
save(fig, "fig_protocol.png")


# ---------------------------------------------------------------------------------------------
# 3) all 14 queries of the trained head on two test images
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import cxr_api as api  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(os.path.join(RES, "attn", "attn_head.pt"), map_location="cpu", weights_only=False)
head = api.AttnHead(**ck["config"])
head.load_state_dict(ck["state_dict"])
head = head.to(dev).eval()
enc = api.RadDino(dev)
LAB = [l.replace("_", " ") for l in ck["labels"]]
def run_one(name):
    img = api.read_xray(os.path.join(RES, "demo_samples", name))
    with torch.no_grad():
        tok = enc.tokens(enc.transform(img)[None], grid=8).to(dev)
        logit, w = head(tok, return_attn=True)
    return img, torch.sigmoid(logit)[0].cpu().numpy(), w


lab_of = samples.set_index("image")["nih_labels"]
score = {}
for nm, lb in lab_of.items():
    if lb != "No Finding":
        _, pp, _ = run_one(nm)
        score[nm] = np.mean([pp[LAB.index(t)] for t in lb.replace("_", " ").split("|")])
ranked = sorted(score, key=score.get, reverse=True)
picks, rest = ranked[:4], ranked[4:8]
print("picked", picks, [round(score[k], 3) for k in picks], "| detection", rest)
SHORT = {"Pleural Thickening": "Pl. thickening"}
fig = plt.figure(figsize=(7.16, 5.55))               # drawn at print size, so font sizes are the printed ones
outer = fig.add_gridspec(2, 2, hspace=0.13, wspace=0.05, left=0.004, right=0.996, top=0.955, bottom=0.004)
for q, name in enumerate(picks):
    img, p, w = run_one(name)
    up = F.interpolate(w[0].reshape(14, 1, 8, 8), size=img.shape, mode="bilinear",
                       align_corners=False)[:, 0].cpu().numpy()
    truth = set(samples.set_index("image").loc[name, "nih_labels"].replace("_", " ").split("|"))
    g = outer[q // 2, q % 2].subgridspec(3, 5, wspace=0.05, hspace=0.2)
    for cell in range(15):
        ax = fig.add_subplot(g[cell // 5, cell % 5])
        ax.imshow(img, cmap="gray", interpolation="lanczos")
        ax.set_xticks([]), ax.set_yticks([])
        k = cell - 1
        pos = k >= 0 and LAB[k] in truth
        if k < 0:
            ax.set_title("input", fontsize=6.2, fontweight="bold", pad=1.8)
            ax.text(0, 1.2, f"({'abcd'[q]})  NIH label: " + ", ".join(sorted(truth)), transform=ax.transAxes,
                    fontsize=7.4, fontweight="bold", va="bottom")
        else:
            m = up[k]
            ax.imshow((m - m.min()) / (m.max() - m.min() + 1e-8), cmap="jet", alpha=0.42)
            ax.set_title(SHORT.get(LAB[k], LAB[k]), fontsize=6.2, color=ORANGE if pos else INK,
                         fontweight="bold" if pos else "normal", pad=1.8)
            ax.text(0.04, 0.04, f"{p[k]:.2f}", transform=ax.transAxes, fontsize=6, color="white",
                    fontweight="bold", bbox=dict(fc="#000000b0", ec="none", pad=0.9))
        for sp in ax.spines.values():
            sp.set_color(ORANGE if pos else GRID)
            sp.set_linewidth(1.6 if pos else 0.5)
save(fig, "fig_attn14.png")

# ---------------------------------------------------------------------------------------------
# 3b) detection results on the four remaining labelled example images. A finding counts as detected when its
# probability exceeds a per-finding threshold: the validation-score quantile that flags as many images as the
# finding's prevalence in NIH. The box encloses the attention region (>= 60% of the peak) around the peak.
from scipy.ndimage import label as cc_label  # noqa: E402

val = np.load(os.path.join(RES, "attn", "preds_attn.npz"))["rad_dino+attn (full)|val"]
prev = {k.lower(): v / 112120 for k, v in NIH_COUNTS.items()}
THR = np.array([np.quantile(val[:, k], 1 - prev[l.lower()]) for k, l in enumerate(LAB)])
COLS = ["#ffd23f", "#3ddbd9", "#ff7eb6", "#8ce36b", "#b69cff"]
fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.58))
fig.subplots_adjust(left=0.004, right=0.996, top=0.93, bottom=0.26, wspace=0.03)
hit = n_lab = extra = 0
for q, (ax, name) in enumerate(zip(axes, rest)):
    img, p, w = run_one(name)
    H, W = img.shape
    truth = set(samples.set_index("image").loc[name, "nih_labels"].replace("_", " ").split("|"))
    found = [k for k in np.argsort(-p) if p[k] >= THR[k]]
    up = F.interpolate(w[0].reshape(14, 1, 8, 8), size=img.shape, mode="bilinear",
                       align_corners=False)[:, 0].cpu().numpy()
    ax.imshow(img, cmap="gray", interpolation="lanczos")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"({'abcd'[q]})", fontsize=8, fontweight="bold", loc="left", pad=2)
    good = [k for k in found if LAB[k] in truth]
    for j, k in enumerate(good):
        m = up[k]
        reg, _ = cc_label(m >= 0.6 * m.max())
        ys, xs = np.where(reg == reg[np.unravel_index(m.argmax(), m.shape)])
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        ax.contourf(m, levels=[0.6 * m.max(), m.max()], colors=[COLS[j]], alpha=0.22)
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=COLS[j], lw=1.5))
        top = y0 > 0.09 * H
        ax.text(min(x0, (0.97 - 0.036 * len(f"{LAB[k]} {p[k]:.2f}")) * W), y0 - 0.012 * H if top else y1 + 0.012 * H, f"{LAB[k]} {p[k]:.2f}",
                fontsize=6.4, fontweight="bold", color="black", va="bottom" if top else "top",
                bbox=dict(fc=COLS[j], ec="none", pad=1.0))
    miss = [l for l in sorted(truth) if LAB.index(l) not in found]
    other = [k for k in found if LAB[k] not in truth]
    hit, n_lab, extra = hit + len(good), n_lab + len(truth), extra + len(other)
    rows = [("Detected: ", ", ".join(LAB[k] for k in good) or "none", "#12805a"),
            ("Missed: ", ", ".join(miss) or "none", "#b3261e"),
            ("Not in label: ", (", ".join(SHORT.get(LAB[k], LAB[k]) for k in other) or "none").replace(
                "Pl. thickening, ", "Pl. thickening,\n"), INK2)]
    for r_, (a_, b_, c_) in enumerate(rows):
        ax.text(0.0, -0.035 - 0.088 * r_, a_ + b_, transform=ax.transAxes, fontsize=5.9, color=c_, va="top",
                linespacing=1.15)
    print("detection", name, "| hit", [LAB[k] for k in good], "| missed", miss, "| extra", [LAB[k] for k in other])
print(f"detection total: {hit} of {n_lab} labelled findings, {extra} not in label")
save(fig, "fig_detection.png")

# ---------------------------------------------------------------------------------------------
# 4) VinDr per-finding dot plot
per = pd.read_csv(os.path.join(RES, "chexfound", "per_label_vindr_chexfound.csv"), index_col=0).drop(index="mean")
order = per["rad_dino+attn s0"].sort_values().index
series = [("finetune (full)", "DenseNet-121 fine-tuned", ORANGE, "o"),
          ("chexfound+attn s0", "CheXFound + LQA", AQUA, "s"),
          ("rad_dino+attn s0", "RAD-DINO + LQA", BLUE, "D")]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for k, lab in enumerate(order):
    vals = [per.loc[lab, c] for c, *_ in series]
    ax.plot([min(vals), max(vals)], [k, k], color=GRID, lw=2, zorder=1)
for c, nm, col, m in series:
    ax.scatter(per.loc[order, c], range(len(order)), color=col, marker=m, s=42, label=nm, zorder=3,
               edgecolor="white", lw=0.6)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{l}  (n+={VINDR_COUNTS[l]})" for l in order], fontsize=8.5)
ax.set_xlabel("AUROC on VinDr-CXR (trained on NIH only)")
ax.legend(frameon=False, fontsize=8, loc="lower right")
clean(ax)
save(fig, "fig_vindr_label.png")

# ---------------------------------------------------------------------------------------------
# 5) seed stability
r = pd.read_csv(os.path.join(RES, "chexfound", "results_chexfound.csv"))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
groups = [("chexfound+attn", "CheXFound + LQA", AQUA, "s"), ("rad_dino+attn", "RAD-DINO + LQA", BLUE, "D"),
          ("ensemble chexfound+attn+rad_dino+attn", "Ensemble of both", PURPLE, "^")]
for ax, col, title in zip(axes, ["nih_test_14", "vindr_9"], ["(a) NIH test, 14 findings", "(b) VinDr-CXR, 9 findings"]):
    ft = r.loc[r.method == "finetune (full)", col].iloc[0]
    ax.axvline(ft, color=ORANGE, ls="--", lw=1.3)
    ax.text(ft, 2.55, " fine-tuned\n DenseNet-121", color=ORANGE, fontsize=8, va="top")
    for i, (g, nm, cc, m) in enumerate(groups):
        v = r.loc[r.group == g, col].values
        ax.scatter(v, [i] * len(v), color=cc, marker=m, s=46, zorder=3, edgecolor="white", lw=0.6)
        ax.errorbar(v.mean(), i - 0.25, xerr=v.std(ddof=1), fmt="|", color=cc, capsize=4, ms=12, lw=1.4)
        ax.text(v.mean(), i - 0.48, f"{v.mean():.3f} ± {v.std(ddof=1):.3f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(3))
    ax.set_yticklabels([g[1] for g in groups] if col == "nih_test_14" else [])
    ax.set_ylim(-0.75, 2.6)
    ax.set_xlabel("mAUROC (dots: seeds 0, 1, 2)")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    clean(ax)
fig.tight_layout(w_pad=1.5)
save(fig, "fig_seeds.png")

# ---------------------------------------------------------------------------------------------
# 6) rank agreement between models on the NIH test set
a = np.load(os.path.join(RES, "attn", "preds_attn.npz"))
b = np.load(os.path.join(RES, "chexfound", "preds_chexfound.npz"))
models = [("RAD-DINO\nMLP (CLS)", a["rad_dino+mlp cls (full)|test"]),
          ("RAD-DINO\nMLP (CLS+mean)", a["rad_dino+mlp cls+meanpatch (full)|test"]),
          ("RAD-DINO\nLQA", a["rad_dino+attn (full)|test"]),
          ("CheXFound\nLQA", b["chexfound+attn s0|test"]),
          ("DenseNet-121\nfine-tuned", a["finetune (full)|test"])]
n = len(models)
M = np.ones((n, n))
for i in range(n):
    for j in range(i + 1, n):
        M[i, j] = M[j, i] = np.mean([spearmanr(models[i][1][:, c], models[j][1][:, c])[0] for c in range(14)])
fig, ax = plt.subplots(figsize=(5.6, 4.7))
im = ax.imshow(M, cmap="Blues", vmin=0.6, vmax=1)
for i in range(n):
    for j in range(n):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if M[i, j] > 0.85 else INK)
ax.set_xticks(range(n)), ax.set_yticks(range(n))
ax.set_xticklabels([" ".join(m[0].split()) for m in models], fontsize=7.8, rotation=35, ha="right")
ax.set_yticklabels([m[0] for m in models], fontsize=7.8)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Spearman ρ of test scores (mean over 14 findings)", fontsize=8)
save(fig, "fig_agreement.png")
print(np.round(M, 3))
