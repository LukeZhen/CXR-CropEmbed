"""
Step-by-step pictures of the real model on one NIH test image, from the input X-ray to the 14 probabilities.
Every panel is computed from the trained RAD-DINO + LQA head (no illustrative numbers).

    set HF_HUB_OFFLINE=1 && python report/make_steps.py     (xray_env; needs results/attn/attn_head.pt)
      -> report/figures/steps/step01_input.png ... step10_output.png, steps_overview.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image
from sklearn.decomposition import PCA

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import cxr_api as api  # noqa: E402

OUT = os.path.join(HERE, "figures", "steps")
os.makedirs(OUT, exist_ok=True)
IMG = os.path.join(ROOT, "results", "demo_samples", "00010568_007.png")
TRUTH = {"Atelectasis", "Effusion"}
INK, INK2, BLUE, ORANGE, GRID = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
FIGSIZE = (6.4, 5.2)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def head_title(fig, n, title, sub):
    fig.suptitle(f"Step {n} · {title}", x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK, y=1.0)
    fig.text(0.02, 0.935, sub, ha="left", fontsize=9.5, color=INK2)


# ---- run the real model, keeping every intermediate ----------------------------------------------------
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(os.path.join(ROOT, "results", "attn", "attn_head.pt"), map_location="cpu", weights_only=False)
head = api.AttnHead(**ck["config"])
head.load_state_dict(ck["state_dict"])
head = head.to(dev).eval()
LAB = [l.replace("_", " ") for l in ck["labels"]]
enc = api.RadDino(dev)

img = api.read_xray(IMG)                                   # H x W uint8
x = enc.transform(img)                                      # 3 x 518 x 518, normalised
with torch.no_grad():
    out = enc.model(pixel_values=x[None].to(dev))
    hid = out.last_hidden_state[0].float()                  # 1 + 1369 tokens x 768
    cls = out.pooler_output[0].float()
    patches = hid[1:]                                       # 1369 x 768
    g = int(round(patches.shape[0] ** 0.5))
    pmap = patches.T.reshape(1, 768, g, g)
    pooled = F.adaptive_avg_pool2d(pmap, 8)[0].flatten(1).T  # 64 x 768
    T = torch.cat([cls[None], pooled], 0)                   # 65 x 768 (the cached matrix)

    tok = head.norm(T)
    cls_n, P = tok[0], tok[1:]
    kv = head.proj(P) + head.pos[0]                          # 64 x 256
    q = head.queries                                         # 14 x 256
    o, w = head.attn(q[None], kv[None], kv[None], need_weights=True, average_attn_weights=True)
    hq = head.norm_q(q + o[0])
    h2 = hq + head.ffn(hq)                                   # 14 x 256
    s_query = (h2 * head.out_w).sum(-1) + head.out_b         # per-finding classifier
    s_skip = head.cls_skip(cls_n)                            # global CLS estimate
    logits = s_query + s_skip
    prob = torch.sigmoid(logits)
    ref = torch.sigmoid(head(T[None]))[0]
assert torch.allclose(prob, ref, atol=1e-5), "manual forward differs from the model"
A = w[0].cpu().numpy()                                       # 14 x 64
prob, s_query, s_skip = prob.cpu().numpy(), s_query.cpu().numpy(), s_skip.cpu().numpy()
x_show = x[0].numpy()

# PCA of the patch tokens -> RGB (the usual way to look at DINO features)
pca = PCA(3).fit(patches.cpu().numpy())


def to_rgb(feats, n):
    z = pca.transform(feats)
    z = (z - z.min(0)) / (z.max(0) - z.min(0) + 1e-8)
    return z.reshape(n, n, 3)


rgb37 = to_rgb(patches.cpu().numpy(), g)
rgb8 = to_rgb(pooled.cpu().numpy(), 8)

# ---- step 1: input ------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.imshow(img, cmap="gray")
ax.set_xticks([]), ax.set_yticks([])
ax.set_xlabel(f"{img.shape[1]} × {img.shape[0]} px, 8-bit grayscale · label: Atelectasis, Effusion",
              fontsize=9.5, color=INK2)
head_title(fig, 1, "Input X-ray", "A frontal chest radiograph from the NIH official test set.")
save(fig, "step01_input.png")

# ---- step 2: preprocessing -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw={"width_ratios": [1, 1.15]})
axes[0].imshow(img, cmap="gray")
axes[0].set_title(f"original {img.shape[1]}×{img.shape[0]}", fontsize=9.5)
im = axes[1].imshow(x_show, cmap="gray")
axes[1].set_title("518×518, normalised", fontsize=9.5)
fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
for a in axes:
    a.set_xticks([]), a.set_yticks([])
fig.text(0.5, 0.02, "resize (bilinear, anti-aliased) → copy to 3 channels → subtract mean, divide by std of the "
         "encoder", ha="center", fontsize=8.5, color=INK2)
head_title(fig, 2, "Preprocessing", "The image is prepared exactly as RAD-DINO expects; no augmentation.")
save(fig, "step02_preprocess.png")

# ---- step 3: patches -----------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw={"width_ratios": [1.3, 1]})
axes[0].imshow(x_show, cmap="gray")
for k in range(0, 519, 14):
    axes[0].axhline(k - 0.5, color="#3fb6e0", lw=0.25)
    axes[0].axvline(k - 0.5, color="#3fb6e0", lw=0.25)
axes[0].add_patch(Rectangle((14 * 14 - 0.5, 14 * 14 - 0.5), 14 * 4, 14 * 4, fill=False, ec=ORANGE, lw=1.5))
axes[0].set_title("37 × 37 = 1,369 patches", fontsize=9.5)
axes[1].imshow(x_show[14 * 14:14 * 18, 14 * 14:14 * 18], cmap="gray")
for k in range(0, 57, 14):
    axes[1].axhline(k - 0.5, color="#3fb6e0", lw=1)
    axes[1].axvline(k - 0.5, color="#3fb6e0", lw=1)
axes[1].set_title("zoom: 4 × 4 patches of 14×14 px", fontsize=9.5)
for a in axes:
    a.set_xticks([]), a.set_yticks([])
head_title(fig, 3, "Split into patches", "The ViT cuts the image into 14×14-pixel patches; each becomes one token.")
save(fig, "step03_patches.png")

# ---- step 4: encoder output ----------------------------------------------------------------------------
fig = plt.figure(figsize=FIGSIZE)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.32], hspace=0.35, wspace=0.08)
a0, a1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
a0.imshow(x_show, cmap="gray")
a0.set_title("input", fontsize=9.5)
a1.imshow(rgb37, interpolation="nearest")
a1.set_title("37×37 patch tokens (768-d, PCA → RGB)", fontsize=9.5)
for a in (a0, a1):
    a.set_xticks([]), a.set_yticks([])
a2 = fig.add_subplot(gs[1, :])
a2.imshow(cls.cpu().numpy().reshape(12, 64), cmap="coolwarm", aspect="auto",
          vmin=-np.percentile(np.abs(cls.cpu().numpy()), 98), vmax=np.percentile(np.abs(cls.cpu().numpy()), 98))
a2.set_xticks([]), a2.set_yticks([])
a2.set_title("CLS token: 768 numbers summarising the whole image", fontsize=9.5)
head_title(fig, 4, "Frozen RAD-DINO encoder", "ViT-B/14, 12 blocks, never trained by us. Similar colours = "
           "similar features (lungs, heart, bones, background).")
save(fig, "step04_encoder.png")

# ---- step 5: pooling -----------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
axes[0].imshow(rgb37, interpolation="nearest")
axes[0].set_title("37×37 tokens", fontsize=9.5)
axes[1].imshow(x_show, cmap="gray")
axes[1].imshow(np.kron(rgb8, np.ones((65, 65, 1)))[:518, :518], alpha=0.55, interpolation="nearest")
for k in range(9):
    axes[1].axhline(k * 518 / 8 - 0.5, color="white", lw=0.8)
    axes[1].axvline(k * 518 / 8 - 0.5, color="white", lw=0.8)
axes[1].set_title("average-pooled to 8×8 = 64 tokens", fontsize=9.5)
for a in axes:
    a.set_xticks([]), a.set_yticks([])
fig.text(0.5, 0.04, "each pooled token = mean of ~21 patch tokens and covers 1/64 of the image", ha="center",
         fontsize=8.5, color=INK2)
head_title(fig, 5, "Average pooling to 8×8", "Keeps heart, hila, apices and costophrenic angles in separate tokens.")
save(fig, "step05_pool.png")

# ---- step 6: token cache -------------------------------------------------------------------------------
Tn = T.cpu().numpy()
v = np.percentile(np.abs(Tn), 98)
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.imshow(Tn, cmap="coolwarm", aspect="auto", vmin=-v, vmax=v, interpolation="nearest")
ax.add_patch(Rectangle((-0.5, -0.5), 768, 1, fill=False, ec=ORANGE, lw=2))
ax.set_yticks([0, 8, 16, 32, 48, 64])
ax.set_yticklabels(["0 = CLS", "8", "16", "32", "48", "64"], fontsize=8)
ax.set_xlabel("768 feature dimensions", fontsize=9)
ax.set_ylabel("token (row 0 = CLS, rows 1–64 = 8×8 grid)", fontsize=9)
head_title(fig, 6, "Token cache T (65 × 768)", "Stored once per image; every training run of the head reads only "
           "this matrix.")
save(fig, "step06_cache.png")

# ---- step 7: keys/values and queries -------------------------------------------------------------------
KV, Q = kv.cpu().numpy(), q.detach().cpu().numpy()
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw={"width_ratios": [64, 30]})
vk = np.percentile(np.abs(KV), 98)
axes[0].imshow(KV, cmap="coolwarm", aspect="auto", vmin=-vk, vmax=vk, interpolation="nearest")
axes[0].set_title("keys = values: 64 × 256", fontsize=9.5)
axes[0].set_xlabel("256 dims", fontsize=8.5)
axes[0].set_ylabel("patch token", fontsize=8.5)
vq = np.percentile(np.abs(Q), 98)
axes[1].imshow(Q, cmap="coolwarm", aspect="auto", vmin=-vq, vmax=vq, interpolation="nearest")
axes[1].set_title("14 label queries (learned)", fontsize=9.5)
axes[1].set_yticks(range(14))
axes[1].set_yticklabels(LAB, fontsize=7)
axes[1].yaxis.tick_right()
axes[1].set_xticks([])
head_title(fig, 7, "Keys, values and label queries", "LayerNorm → Linear 768→256 + position embedding. Each "
           "finding owns one query vector.")
save(fig, "step07_kv_queries.png")

# ---- step 8: attention matrix --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=FIGSIZE)
im = ax.imshow(A, cmap="magma", aspect="auto", interpolation="nearest")
ax.set_yticks(range(14))
ax.set_yticklabels([("● " if l in TRUTH else "") + l for l in LAB], fontsize=8)
for t_ in ax.get_yticklabels():
    if t_.get_text().startswith("●"):
        t_.set_color(ORANGE)
        t_.set_fontweight("bold")
ax.set_xlabel("64 patch tokens (row by row of the 8×8 grid)", fontsize=9)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("attention weight (row sums to 1)", fontsize=8)
head_title(fig, 8, "Cross-attention A = softmax(QKᵀ/√dₖ)", "Each row: how much one finding looks at each region "
           "(mean of 8 heads). ● = labelled finding.")
save(fig, "step08_attention.png")

# ---- step 9: attention maps ----------------------------------------------------------------------------
up = F.interpolate(torch.tensor(A).reshape(14, 1, 8, 8), size=img.shape, mode="bilinear",
                   align_corners=False)[:, 0].numpy()
fig, axes = plt.subplots(2, 7, figsize=(FIGSIZE[0] * 1.25, FIGSIZE[1] * 0.78))
for k, ax in enumerate(axes.flat):
    ax.imshow(img, cmap="gray")
    m = up[k]
    ax.imshow((m - m.min()) / (m.max() - m.min() + 1e-8), cmap="jet", alpha=0.42)
    ax.set_xticks([]), ax.set_yticks([])
    pos = LAB[k] in TRUTH
    for sp in ax.spines.values():
        sp.set_color(ORANGE if pos else GRID)
        sp.set_linewidth(2.4 if pos else 0.6)
    ax.set_title(LAB[k], fontsize=7.5, color=ORANGE if pos else INK, fontweight="bold" if pos else "normal")
fig.subplots_adjust(wspace=0.05, hspace=0.25, top=0.8)
head_title(fig, 9, "Attention maps", "Each row of A reshaped to 8×8 and laid over the X-ray. Orange = labelled "
           "finding.")
save(fig, "step09_maps.png")

# ---- step 10: scores and probabilities ----------------------------------------------------------------
order = np.argsort(prob)
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw={"width_ratios": [1.1, 1]}, sharey=True)
yy = np.arange(14)
axes[0].barh(yy, s_query[order], color=BLUE, height=0.38, label="own classifier  wᵀh′ + b")
axes[0].barh(yy + 0.38, s_skip[order], color="#9a9893", height=0.38, label="CLS skip")
axes[0].scatter(logits.cpu().numpy()[order], yy + 0.19, color=INK, s=16, zorder=3, label="score s = sum")
axes[0].axvline(0, color=INK2, lw=0.8)
axes[0].set_xlabel("logit", fontsize=9)
axes[0].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
axes[0].set_yticks(yy + 0.19)
axes[0].set_yticklabels([LAB[i] for i in order], fontsize=8)
cols = [ORANGE if LAB[i] in TRUTH else BLUE for i in order]
axes[1].barh(yy + 0.19, prob[order], color=cols, height=0.6)
for k, i in enumerate(order):
    axes[1].text(prob[i] + 0.01, k + 0.19, f"{prob[i]:.2f}", va="center", fontsize=7.5)
axes[1].set_xlim(0, 1)
axes[1].set_xlabel("probability p = σ(s)", fontsize=9)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
head_title(fig, 10, "Scores → 14 probabilities", "Per-finding classifier + global CLS estimate, then sigmoid. "
           "Orange = labelled finding.")
save(fig, "step10_output.png")

# ---- overview: all ten steps with arrows ---------------------------------------------------------------
names = sorted(f for f in os.listdir(OUT) if f.startswith("step") and f[4].isdigit())
ims = [Image.open(os.path.join(OUT, n)).convert("RGB") for n in names]
fig = plt.figure(figsize=(26, 12.5))
fig.suptitle("From X-ray to 14 probabilities — the real Crop-then-Embed model, step by step", fontsize=22,
             fontweight="bold", x=0.01, ha="left", y=0.995)
fig.text(0.01, 0.945, "Stage I (frozen, run once): steps 1–6   ·   Stage II (trained LQA head): steps 7–10   ·   "
         "NIH test image labelled Atelectasis + Effusion", fontsize=13, color=INK2)
W_, H_, X0, Y = 0.18, 0.4, 0.01, [0.5, 0.04]
boxes = []
for k, im_ in enumerate(ims):
    r, c = divmod(k, 5)
    x0 = X0 + c * (W_ + 0.018)
    ax = fig.add_axes([x0, Y[r], W_, H_])
    ax.imshow(im_)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), im_.size[0] - 1, im_.size[1] - 1, fill=False,
                           ec="#3fb6e0" if k < 6 else ORANGE, lw=2.5))
    boxes.append((x0, Y[r]))
for k in range(len(ims) - 1):
    (xa, ya), (xb, yb) = boxes[k], boxes[k + 1]
    if ya == yb:
        fig.add_artist(FancyArrowPatch((xa + W_ + 0.001, ya + H_ / 2), (xb - 0.001, yb + H_ / 2),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                       color=INK2))
    else:
        fig.add_artist(FancyArrowPatch((xa + W_ / 2, ya - 0.005), (xb + W_ / 2, yb + H_ + 0.005),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                       color=INK2, connectionstyle="arc3,rad=0.0"))
fig.savefig(os.path.join(OUT, "steps_overview.png"), dpi=150, facecolor="white")
plt.close(fig)
print("wrote steps_overview.png")
print("probabilities:", {LAB[i]: round(float(prob[i]), 3) for i in np.argsort(-prob)[:5]})
