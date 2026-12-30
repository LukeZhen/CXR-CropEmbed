"""
cxr_api — the "API" layer of the CXR-CropEmbed project.

Every expensive, reusable step is exposed as a small callable service so that each
step runs once, caches its output to disk, and the training stage only touches cheap
cached arrays:

    nih = load_nih(root)                               # metadata + official split
    boxes = LungCropper(device).boxes_for(nih.df)      # "crop API"  -> boxes.csv
    emb = get_embedder("rad_dino", device)             # "embedding API"
    extract_embeddings(nih.df, emb, boxes, out_dir)    # -> {name}_{view}.npy cache
    head = train_head(Xtr, Ytr, Xva, Yva)              # seconds/minutes, not hours
    metrics = evaluate(Yte, head.predict(Xte))         # per-label AUROC + mean

The same file is inlined into every Kaggle notebook by build_notebooks.py.
"""
import glob
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]


# --------------------------------------------------------------------------------------
# Data: NIH ChestX-ray14 metadata + official patient-wise split
# --------------------------------------------------------------------------------------

@dataclass
class NIH:
    df: pd.DataFrame  # columns: image, path, patient, split, + one 0/1 column per label

    def labels(self, split):
        return self.df.loc[self.df.split == split, LABELS].to_numpy(np.float32)

    def index(self, split):
        return np.flatnonzero(self.df.split.to_numpy() == split)


def _find(root, name):
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def load_nih(root, val_frac=0.1, seed=0, limit=None):
    """Index the NIH dataset (Kaggle layout: images_0xx/images/*.png).

    Test = official test_list.txt. Val is carved out of train_val_list.txt by
    *patient* so no patient appears in two splits.
    """
    entry = pd.read_csv(_find(root, "Data_Entry_2017*.csv"))
    entry = entry.rename(columns={"Image Index": "image", "Patient ID": "patient"})
    paths = {os.path.basename(p): p for p in glob.glob(os.path.join(root, "**", "*.png"), recursive=True)}
    entry["path"] = entry.image.map(paths)
    missing = entry.path.isna().sum()
    if missing:
        print(f"[load_nih] warning: {missing} images listed in csv but not found, dropped")
        entry = entry.dropna(subset=["path"])

    findings = entry["Finding Labels"].str.split("|")
    for lab in LABELS:
        entry[lab] = findings.map(lambda f, lab=lab: int(lab in f)).astype(np.int8)

    test_ids = set(open(_find(root, "test_list.txt")).read().split())
    entry["split"] = np.where(entry.image.isin(test_ids), "test", "train")
    train_patients = np.array(sorted(entry.loc[entry.split == "train", "patient"].unique()))
    rng = np.random.RandomState(seed)
    val_patients = set(rng.choice(train_patients, int(len(train_patients) * val_frac), replace=False))
    entry.loc[(entry.split == "train") & entry.patient.isin(val_patients), "split"] = "val"

    df = entry[["image", "path", "patient", "split"] + LABELS].reset_index(drop=True)
    assert not set(df[df.split == "test"].patient) & set(df[df.split == "val"].patient), \
        "patient leakage between val and test"
    df["row"] = np.arange(len(df))  # row in the full index = row in every cached embedding file
    if limit:  # quick debugging runs: at most `limit` images per split
        df = df.sample(frac=1, random_state=seed).groupby("split").head(limit).reset_index(drop=True)
    print("[load_nih]", df.split.value_counts().to_dict())
    return NIH(df)


def read_xray(path):
    """Grayscale uint8 HxW (a few NIH PNGs are RGBA)."""
    return np.array(Image.open(path).convert("L"))


def apply_crop(img, box, square=True):
    """Crop HxW image to box=(x0,y0,x1,y1) in pixel coords; optionally pad box to a square
    (keeps the aspect ratio the backbones were pretrained on)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    if square:
        side = max(x1 - x0, y1 - y0)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        x0, x1 = cx - side // 2, cx - side // 2 + side
        y0, y1 = cy - side // 2, cy - side // 2 + side
        # shift back inside the image instead of shrinking
        dx = max(0, -x0) - max(0, x1 - w)
        dy = max(0, -y0) - max(0, y1 - h)
        x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    return img[y0:y1, x0:x1]


class _ImageDS(torch.utils.data.Dataset):
    def __init__(self, paths, transform, boxes=None):
        self.paths, self.transform, self.boxes = list(paths), transform, boxes

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = read_xray(self.paths[i])
        size = np.array(img.shape[::-1], np.float32)  # (w, h)
        if self.boxes is not None:
            img = apply_crop(img, self.boxes[i])
        return self.transform(img), size


def _loader(paths, transform, boxes=None, batch_size=32, num_workers=4):
    return torch.utils.data.DataLoader(
        _ImageDS(paths, transform, boxes), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available())


# --------------------------------------------------------------------------------------
# Crop API: lung ROI from the torchxrayvision ChestX-Det PSPNet
# --------------------------------------------------------------------------------------

class LungCropper:
    """Lung bounding box per image = union of 'Left Lung' + 'Right Lung' masks, plus a
    margin. Falls back to the full image when the mask is implausibly small (segmentation
    failure, lateral-ish view, ...). Boxes are in original pixel coordinates."""

    RES = 512

    def __init__(self, device="cuda", margin=0.08, min_area=0.15, thresh=0.5):
        import torchxrayvision as xrv
        self.model = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
        self.lung_idx = [self.model.targets.index("Left Lung"), self.model.targets.index("Right Lung")]
        self.device, self.margin, self.min_area, self.thresh = device, margin, min_area, thresh

    def _transform(self, img):
        x = torch.from_numpy(img).float()[None, None]
        x = F.interpolate(x, size=(self.RES, self.RES), mode="area")[0]
        return x / 255.0 * 2048 - 1024  # xrv expects [-1024, 1024]

    @torch.no_grad()
    def masks(self, x):
        """x: Bx1x512x512 in xrv range -> Bx512x512 bool lung mask."""
        y = torch.sigmoid(self.model(x.to(self.device)))
        return (y[:, self.lung_idx] > self.thresh).any(1).cpu().numpy()

    def box_from_mask(self, m, w, h):
        ys, xs = np.nonzero(m)
        s = self.RES
        if len(xs) == 0:
            return (0, 0, w, h), False
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if (x1 - x0) * (y1 - y0) < self.min_area * s * s:
            return (0, 0, w, h), False
        mx, my = self.margin * (x1 - x0), self.margin * (y1 - y0)
        x0, x1 = max(0, x0 - mx), min(s, x1 + mx)
        y0, y1 = max(0, y0 - my), min(s, y1 + my)
        return (x0 * w / s, y0 * h / s, x1 * w / s, y1 * h / s), True

    def boxes_for(self, df, batch_size=16, num_workers=4, out_csv=None):
        rows = []
        dl = _loader(df.path, self._transform, batch_size=batch_size, num_workers=num_workers)
        t0, k = time.time(), 0
        for x, sizes in dl:
            for m, (w, h) in zip(self.masks(x), sizes.numpy()):
                box, ok = self.box_from_mask(m, w, h)
                rows.append((df.image.iloc[k], *box, ok))
                k += 1
            if k % (batch_size * 200) < batch_size:
                print(f"  crop {k}/{len(df)}  {k / (time.time() - t0):.1f} img/s")
        out = pd.DataFrame(rows, columns=["image", "x0", "y0", "x1", "y1", "ok"])
        print(f"[LungCropper] fallback to full image for {(~out.ok).sum()} / {len(out)} images")
        if out_csv:
            out.to_csv(out_csv, index=False)
        return out


def boxes_array(df, boxes_df):
    """Align a boxes.csv to df row order -> Nx4 float array."""
    b = boxes_df.set_index("image").loc[df.image, ["x0", "y0", "x1", "y1"]]
    return b.to_numpy(np.float32)


# --------------------------------------------------------------------------------------
# Embedding API: frozen backbones behind one interface
# --------------------------------------------------------------------------------------

class Embedder:
    name: str
    dim: int

    def transform(self, img_u8):  # HxW uint8 -> CxHxW float tensor
        raise NotImplementedError

    @torch.no_grad()
    def __call__(self, x):  # batch tensor -> BxD float tensor
        raise NotImplementedError


def _resize_u8(img, size):
    x = torch.from_numpy(img).float()[None, None] / 255.0
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)[0]


_IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
_IMNET_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class TorchvisionDenseNet(Embedder):
    """Generic ImageNet DenseNet-121 (the CheXNet backbone, but frozen)."""
    name, dim = "imagenet_densenet121", 1024

    def __init__(self, device):
        import torchvision
        m = torchvision.models.densenet121(weights="IMAGENET1K_V1")
        self.model, self.device = m.features.to(device).eval(), device

    def transform(self, img):
        return (_resize_u8(img, 224).repeat(3, 1, 1) - _IMNET_MEAN) / _IMNET_STD

    @torch.no_grad()
    def __call__(self, x):
        f = F.relu(self.model(x.to(self.device)))
        return F.adaptive_avg_pool2d(f, 1).flatten(1)


class XRVDenseNet(Embedder):
    """torchxrayvision DenseNet-121, supervised on CheXpert only by default — chosen so
    no NIH *labels* leak into the frozen features (the 'all'/'nih' weights saw NIH)."""
    dim = 1024

    def __init__(self, device, weights="densenet121-res224-chex"):
        import torchxrayvision as xrv
        self.model = xrv.models.DenseNet(weights=weights).to(device).eval()
        self.name, self.device = "xrv_" + weights.split("-")[-1], device

    def transform(self, img):
        return _resize_u8(img, 224) * 2048 - 1024

    @torch.no_grad()
    def __call__(self, x):
        return self.model.features2(x.to(self.device))


class RadDino(Embedder):
    """microsoft/rad-dino (DINOv2 ViT-B/14, self-supervised on 5 public CXR datasets incl.
    NIH images — images only, no labels). CLS token, 518px."""
    name, dim = "rad_dino", 768

    def __init__(self, device):
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
        self.model = AutoModel.from_pretrained("microsoft/rad-dino").to(device).eval()
        self.device = device
        self.size = self.proc.crop_size["height"] if hasattr(self.proc, "crop_size") else 518
        self.mean = torch.tensor(self.proc.image_mean)[:, None, None]
        self.std = torch.tensor(self.proc.image_std)[:, None, None]

    def transform(self, img):
        return (_resize_u8(img, self.size).repeat(3, 1, 1) - self.mean) / self.std

    @torch.no_grad()
    def __call__(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device != "cpu"):
            out = self.model(pixel_values=x.to(self.device))
        return out.pooler_output.float()

    @torch.no_grad()
    def tokens(self, x, grid=8):
        """CLS + patch tokens average-pooled to a grid x grid map: B x (1 + grid**2) x 768.
        Pooling 37x37 -> 8x8 keeps the cache at ~11 GB for all of NIH instead of ~230 GB."""
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device != "cpu"):
            out = self.model(pixel_values=x.to(self.device))
        h = out.last_hidden_state.float()
        n = h.shape[1] - 1
        g = int(round(n ** 0.5))
        assert g * g == n, f"expected CLS + a square patch grid, got {h.shape[1]} tokens"
        patches = h[:, 1:].transpose(1, 2).reshape(len(h), -1, g, g)
        patches = F.adaptive_avg_pool2d(patches, grid).flatten(2).transpose(1, 2)
        return torch.cat([out.pooler_output.float()[:, None], patches], 1)


class _ViTTokens(nn.Module):
    """DINOv2-code ViT -> CLS + patch tokens pooled to grid x grid. Autocast lives inside
    forward so it also applies in nn.DataParallel's worker threads."""

    def __init__(self, vit, grid, amp):
        super().__init__()
        self.vit, self.grid, self.amp = vit, grid, amp

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            out = self.vit.forward_features(x)
        cls, p = out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float()  # registers excluded
        g = int(round(p.shape[1] ** 0.5))
        assert g * g == p.shape[1], f"expected a square patch grid, got {p.shape[1]} patches"
        p = p.transpose(1, 2).reshape(len(p), -1, g, g)
        p = F.adaptive_avg_pool2d(p, self.grid).flatten(2).transpose(1, 2)
        return torch.cat([cls[:, None], p], 1)


class CheXFound(Embedder):
    """DIAL-RPI/CheXFound: DINOv2 ViT-L/16 + 4 registers, SwiGLU, 512 px, self-supervised on
    CXR-987K (12 public CXR sets incl. all NIH images — images only, no labels). Built with
    Meta's DINOv2 code (torch.hub) and loaded strictly from the Hugging Face safetensors.
    Preprocessing as the authors' eval transform: per-image min-max to [0, 1], ImageNet norm.
    Uses every visible GPU (nn.DataParallel) — ViT-L at 512 px is ~3x RAD-DINO's cost."""
    name, dim, size = "chexfound", 1024, 512

    def __init__(self, device):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        vit = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg", pretrained=False,
                             patch_size=16, img_size=self.size, ffn_layer="swiglufused", block_chunks=0,
                             trust_repo=True, skip_validation=True)
        sd = load_file(hf_hub_download("DIAL-RPI/CheXFound", "model.safetensors"))
        # HF export renamed LayerScale's gamma -> weight and prefixed everything with "model."
        sd = {k[len("model."):].replace(".ls1.weight", ".ls1.gamma").replace(".ls2.weight", ".ls2.gamma"): v
              for k, v in sd.items()}
        vit.load_state_dict(sd, strict=True)
        self.model, self.device = vit.to(device).eval(), device
        self._nets = {}

    def transform(self, img):
        x = _resize_u8(img, self.size)
        x = (x - x.min()) / (x.max() - x.min()).clamp_min(1e-6)
        return (x.repeat(3, 1, 1) - _IMNET_MEAN) / _IMNET_STD

    def _net(self, grid):
        if grid not in self._nets:
            net = _ViTTokens(self.model, grid, amp=self.device != "cpu")
            if self.device != "cpu" and torch.cuda.device_count() > 1:
                net = nn.DataParallel(net)
            self._nets[grid] = net
        return self._nets[grid]

    @torch.no_grad()
    def tokens(self, x, grid=8):
        """CLS + patch tokens (32x32 grid at 512 px) average-pooled to grid x grid: B x (1 + grid**2) x 1024."""
        return self._net(grid)(x.to(self.device))

    @torch.no_grad()
    def __call__(self, x):
        return self.tokens(x, 1)[:, 0]


class BiomedCLIP(Embedder):
    """microsoft/BiomedCLIP (ViT-B/16, CLIP-trained on PubMed figure-caption pairs)."""
    name, dim = "biomedclip", 512

    def __init__(self, device):
        import open_clip
        self.model, _ = open_clip.create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
        self.model = self.model.to(device).eval()
        self.device = device
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]

    def transform(self, img):
        return (_resize_u8(img, 224).repeat(3, 1, 1) - self.mean) / self.std

    @torch.no_grad()
    def __call__(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device != "cpu"):
            return self.model.encode_image(x.to(self.device)).float()


EMBEDDERS = {
    "imagenet_densenet121": TorchvisionDenseNet,
    "xrv_chex": XRVDenseNet,
    "rad_dino": RadDino,
    "biomedclip": BiomedCLIP,
    "chexfound": CheXFound,
}


def get_embedder(name, device="cuda"):
    return EMBEDDERS[name](device)


def extract_embeddings(df, embedder, boxes=None, out_dir=".", views=("full", "crop"),
                       batch_size=64, num_workers=4):
    """Writes {out_dir}/{embedder}_{view}.npy (float16, row-aligned with df). Skips views
    whose file already exists, so a timed-out Kaggle session can just be re-run."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for view in views:
        path = os.path.join(out_dir, f"{embedder.name}_{view}.npy")
        paths[view] = path
        if os.path.exists(path):
            print(f"[extract] {path} exists, skipping")
            continue
        b = boxes if view == "crop" else None
        if view == "crop" and b is None:
            raise ValueError("crop view needs boxes")
        dl = _loader(df.path, embedder.transform, b, batch_size, num_workers)
        feats, t0 = [], time.time()
        for i, (x, _) in enumerate(dl):
            feats.append(embedder(x).cpu().numpy().astype(np.float16))
            if i % 200 == 0:
                print(f"  {embedder.name}/{view} {i * batch_size}/{len(df)} "
                      f"{(i + 1) * batch_size / (time.time() - t0):.1f} img/s")
        np.save(path, np.concatenate(feats))
        print(f"[extract] wrote {path}")
    return paths


def extract_tokens(df, embedder, out_path, grid=8, batch_size=32, num_workers=4):
    """Like extract_embeddings, but caches CLS + pooled patch tokens (embedder.tokens) for
    the full image: out_path holds N x (1 + grid**2) x D float16, row-aligned with df.
    Written through a memmap so the ~11 GB array never sits in RAM; a crashed run leaves
    only a .partial file, so an existing out_path is always complete and is skipped."""
    from numpy.lib.format import open_memmap
    if os.path.exists(out_path):
        print(f"[tokens] {out_path} exists, skipping")
        return out_path
    tmp = out_path[:-4] + ".partial.npy"
    arr, k, t0 = None, 0, time.time()
    for i, (x, _) in enumerate(_loader(df.path, embedder.transform, None, batch_size, num_workers)):
        tok = embedder.tokens(x, grid).cpu().numpy().astype(np.float16)
        if arr is None:
            arr = open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(df), *tok.shape[1:]))
        arr[k:k + len(tok)] = tok
        k += len(tok)
        if i % 200 == 0:
            print(f"  {embedder.name}/tokens {k}/{len(df)} {k / (time.time() - t0):.1f} img/s")
    arr.flush()
    del arr
    os.replace(tmp, out_path)
    print(f"[tokens] wrote {out_path}")
    return out_path


# --------------------------------------------------------------------------------------
# Head training + evaluation
# --------------------------------------------------------------------------------------

def load_token_cache(filename, images=None, index_name="index.csv", root="/kaggle/input"):
    """Find a token file written by extract_tokens (any input under root) and return
    (memmap, rows, index) with rows[i] = the cache row of images[i], matched by image name
    via the index csv saved next to it — so a LIMIT subset or another row order is still
    safe. images=None takes every row in cache order."""
    hits = sorted(glob.glob(os.path.join(root, "**", filename), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{filename} not found under {root} — add the notebook that wrote it as an input")
    T = np.load(hits[0], mmap_mode="r")
    idx = pd.read_csv(os.path.join(os.path.dirname(hits[0]), index_name))
    assert len(idx) == len(T), f"{index_name} has {len(idx)} rows but {hits[0]} has {len(T)}"
    if images is None:
        return T, np.arange(len(T)), idx
    rows = pd.Index(idx.image.astype(str)).get_indexer(pd.Series(images).astype(str))
    assert (rows >= 0).all(), f"{(rows < 0).sum()} images are missing from {hits[0]}"
    return T, rows, idx


def per_label_auroc(y, p):
    return np.array([roc_auc_score(y[:, j], p[:, j]) if 0 < y[:, j].sum() < len(y) else np.nan
                     for j in range(y.shape[1])])


def evaluate(y, p, n_boot=0, seed=0):
    aucs = per_label_auroc(y, p)
    out = {"mean_auroc": float(np.nanmean(aucs)), **{f"auroc_{l}": float(a) for l, a in zip(LABELS, aucs)}}
    if n_boot:
        rng, means = np.random.RandomState(seed), []
        for _ in range(n_boot):
            idx = rng.randint(0, len(y), len(y))
            means.append(np.nanmean(per_label_auroc(y[idx], p[idx])))
        out["ci_low"], out["ci_high"] = map(float, np.percentile(means, [2.5, 97.5]))
    return out


class Head(nn.Module):
    def __init__(self, d_in, n_out=len(LABELS), kind="linear", hidden=512, dropout=0.3):
        super().__init__()
        if kind == "linear":
            self.net = nn.Linear(d_in, n_out)
        else:
            self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, n_out))
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)

    @torch.no_grad()
    def predict(self, X, batch=8192):
        self.eval()
        dev = self.mu.device
        return np.concatenate([torch.sigmoid(self(torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=dev))).cpu().numpy()
                               for i in range(0, len(X), batch)])


def train_head(Xtr, Ytr, Xva, Yva, kind="linear", epochs=60, lr=1e-3, wd=1e-4, batch=1024,
               patience=8, device=None, seed=0, verbose=True):
    """Standardize -> linear/MLP -> BCE, AdamW + cosine, early stop on val mean AUROC."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.float32, device=device)
    head = Head(Xtr.shape[1], Ytr.shape[1], kind).to(device)
    head.mu.copy_(Xtr_t.mean(0))
    head.sd.copy_(Xtr_t.std(0) + 1e-6)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(Xtr_t), device=device)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = F.binary_cross_entropy_with_logits(head(Xtr_t[idx]), Ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        val = evaluate(Yva, head.predict(Xva))["mean_auroc"]
        if val > best:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
        if verbose and (ep % 5 == 0 or bad == 0):
            print(f"    ep {ep:02d} loss {loss.item():.4f} val mAUROC {val:.4f}{' *' if bad == 0 else ''}")
        if bad >= patience:
            break
    head.load_state_dict(best_state)
    head.best_val = best
    return head


class AttnHead(nn.Module):
    """Head over cached ViT tokens (CLS + pooled patches). One learned query per label
    cross-attends to the patch tokens (ML-Decoder / CheXFound-GLoRI style), so each disease
    can look at its own region; a linear skip from CLS keeps the global view."""

    def __init__(self, d_in, n_patches, n_out=len(LABELS), d=256, heads=8, dropout=0.1):
        super().__init__()
        self.config = dict(d_in=d_in, n_patches=n_patches, n_out=n_out, d=d, heads=heads, dropout=dropout)
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.randn(1, n_patches, d) * 0.02)
        self.queries = nn.Parameter(torch.randn(n_out, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.out_w = nn.Parameter(torch.randn(n_out, d) * 0.02)  # one output vector per label
        self.out_b = nn.Parameter(torch.zeros(n_out))
        self.cls_skip = nn.Linear(d_in, n_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, tok, return_attn=False):
        tok = self.norm(tok.float())
        cls, patches = tok[:, 0], tok[:, 1:]
        kv = self.proj(patches) + self.pos
        q = self.queries.expand(len(tok), -1, -1)
        o, w = self.attn(q, kv, kv, need_weights=return_attn)  # w: B x labels x patches
        h = self.norm_q(q + self.drop(o))
        h = h + self.ffn(h)
        logits = (h * self.out_w).sum(-1) + self.out_b + self.cls_skip(self.drop(cls))
        return (logits, w) if return_attn else logits

    @torch.no_grad()
    def predict(self, T, batch=1024, return_attn=False):
        """Probabilities N x labels; with return_attn also attention N x labels x patches."""
        self.eval()
        dev = self.out_b.device
        ps, ws = [], []
        for i in range(0, len(T), batch):
            x = torch.as_tensor(np.asarray(T[i:i + batch]), device=dev)
            if return_attn:
                logits, w = self(x, return_attn=True)
                ws.append(w.cpu().numpy())
            else:
                logits = self(x)
            ps.append(torch.sigmoid(logits).cpu().numpy())
        p = np.concatenate(ps)
        return (p, np.concatenate(ws)) if return_attn else p


def train_attn_head(Ttr, Ytr, Tva, Yva, epochs=30, lr=5e-4, wd=0.05, batch=256, patience=5,
                    device=None, seed=0, verbose=True, **head_kw):
    """train_head for AttnHead: BCE, AdamW + cosine, early stop on val mean AUROC.
    T* are N x (1 + patches) x D token arrays (float16 is fine); batches go to the GPU one
    at a time, so the train set only has to fit in host RAM."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    head = AttnHead(Ttr.shape[2], Ttr.shape[1] - 1, Ytr.shape[1], **head_kw).to(device)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        head.train()
        t0 = time.time()
        perm = rng.permutation(len(Ttr))
        for i in range(0, len(perm), batch):
            idx = np.sort(perm[i:i + batch])
            x = torch.as_tensor(np.asarray(Ttr[idx]), device=device)
            loss = F.binary_cross_entropy_with_logits(head(x), Ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        val = evaluate(Yva, head.predict(Tva))["mean_auroc"]
        if val > best:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
        if verbose:
            print(f"    ep {ep:02d} loss {loss.item():.4f} val mAUROC {val:.4f}{' *' if bad == 0 else ''}"
                  f"  {time.time() - t0:.0f}s")
        if bad >= patience:
            break
    head.load_state_dict(best_state)
    head.best_val = best
    return head


# --------------------------------------------------------------------------------------
# End-to-end baseline: CheXNet-style DenseNet-121 fine-tuning (no API caching)
# --------------------------------------------------------------------------------------

class _TrainDS(_ImageDS):
    def __init__(self, paths, labels, boxes, size, train):
        import torchvision.transforms as T
        aug = [T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)), T.RandomRotation(7)] \
            if train else [T.Resize(size, antialias=True), T.CenterCrop(size)]
        self.tf = T.Compose(aug)
        super().__init__(paths, self._t, boxes)
        self.labels = labels

    def _t(self, img):
        x = torch.from_numpy(np.ascontiguousarray(img)).float()[None] / 255.0
        x = self.tf(x).repeat(3, 1, 1)
        return (x - _IMNET_MEAN) / _IMNET_STD

    def __getitem__(self, i):
        x, _ = super().__getitem__(i)
        return x, self.labels[i]


def _densenet_loader(paths, labels, boxes, size, train, batch_size, num_workers):
    ds = _TrainDS(paths, labels, boxes, size, train)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=train, drop_last=train,
                                       num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                                       persistent_workers=num_workers > 0)


def build_densenet(ckpt=None, device="cuda"):
    """DenseNet-121 with a 14-way head; loads a finetune_densenet checkpoint if given."""
    import torchvision
    model = torchvision.models.densenet121(weights=None if ckpt else "IMAGENET1K_V1")
    model.classifier = nn.Linear(1024, len(LABELS))
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.to(device)


@torch.no_grad()
def predict_densenet(model, loader_or_paths, boxes=None, size=224, batch_size=64, num_workers=4, device="cuda"):
    """Sigmoid probabilities (N x 14). Accepts a DataLoader or a list of image paths."""
    loader = loader_or_paths
    if not isinstance(loader, torch.utils.data.DataLoader):
        paths = list(loader_or_paths)
        loader = _densenet_loader(paths, np.zeros((len(paths), len(LABELS)), np.float32), boxes, size,
                                  False, batch_size, num_workers)
    model.eval()
    ps = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device != "cpu"):
            ps.append(torch.sigmoid(model(x.to(device)).float()).cpu().numpy())
    return np.concatenate(ps)


def finetune_densenet(nih, boxes=None, size=224, epochs=8, lr=1e-4, batch_size=48,
                      num_workers=4, device="cuda", ckpt="densenet_best.pth", max_train=None):
    """ImageNet DenseNet-121, all layers trained, BCE, Adam, val-AUROC model selection.
    boxes=None -> full image; boxes=Nx4 aligned with nih.df -> lung crop."""
    df = nih.df
    Y = df[LABELS].to_numpy(np.float32)

    def dl(split, train):
        idx = nih.index(split)
        if train and max_train:
            idx = idx[:max_train]
        return _densenet_loader(df.path.iloc[idx], Y[idx], None if boxes is None else boxes[idx], size,
                                train, batch_size, num_workers)

    tr, va, te = dl("train", True), dl("val", False), dl("test", False)
    model = build_densenet(device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(tr), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device != "cpu")

    def predict(loader):
        return predict_densenet(model, loader, device=device)

    best, history = -1, []
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for i, (x, y) in enumerate(tr):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device != "cpu"):
                loss = F.binary_cross_entropy_with_logits(model(x.to(device)).float(), y.to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if i % 300 == 0:
                print(f"  ep {ep} it {i}/{len(tr)} loss {loss.item():.4f} {time.time() - t0:.0f}s")
        val = evaluate(nih.labels("val"), predict(va))["mean_auroc"]
        history.append(val)
        print(f"ep {ep}: val mAUROC {val:.4f}")
        if val > best:
            best = val
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return predict(te), best, history


# --------------------------------------------------------------------------------------
# Analysis: paired significance, operating-point metrics, embedding similarity
# --------------------------------------------------------------------------------------

def paired_bootstrap(y, pa, pb, n_boot=1000, seed=0):
    """Mean-AUROC difference A - B resampling the *same* test images for both models.
    Returns diff, 95% CI and a two-sided bootstrap p-value."""
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y), len(y))
        diffs.append(np.nanmean(per_label_auroc(y[idx], pa[idx])) - np.nanmean(per_label_auroc(y[idx], pb[idx])))
    diffs = np.array(diffs)
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    obs = np.nanmean(per_label_auroc(y, pa)) - np.nanmean(per_label_auroc(y, pb))
    return {"diff": float(obs), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "p_value": float(p)}


def threshold_metrics(y_val, p_val, y_test, p_test, rule="f1", labels=LABELS):
    """Pick one threshold per label on val (max F1, or Youden J), then report
    sensitivity / specificity / PPV / F1 / accuracy on test."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    rows = []
    for j, lab in enumerate(labels):
        yv, pv = y_val[:, j], p_val[:, j]
        if rule == "f1":
            pr, rc, th = precision_recall_curve(yv, pv)
            f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
            t = th[np.nanargmax(f1[:-1])]
        else:
            fpr, tpr, th = roc_curve(yv, pv)
            t = th[np.argmax(tpr - fpr)]
        yt, pred = y_test[:, j].astype(bool), p_test[:, j] >= t
        tp, fp = (pred & yt).sum(), (pred & ~yt).sum()
        fn, tn = (~pred & yt).sum(), (~pred & ~yt).sum()
        sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
        ppv = tp / max(tp + fp, 1)
        rows.append({"label": lab, "threshold": float(t), "prevalence": float(yt.mean()),
                     "sensitivity": sens, "specificity": spec, "ppv": ppv,
                     "f1": 2 * ppv * sens / max(ppv + sens, 1e-9), "accuracy": (tp + tn) / len(yt)})
    out = pd.DataFrame(rows).set_index("label")
    out.loc["mean"] = out.mean()
    return out


def rowwise_cosine(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    a = a - a.mean(0)  # centre per view so the shared mean direction doesn't dominate
    b = b - b.mean(0)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)


# --------------------------------------------------------------------------------------
# External validation: VinDr-CXR (Vietnam), radiologist labels
# --------------------------------------------------------------------------------------

# VinDr-CXR class -> NIH label(s); a model's score for "Nodule/Mass" = max(Mass, Nodule)
VINDR_TO_NIH = {
    "Atelectasis": ["Atelectasis"],
    "Cardiomegaly": ["Cardiomegaly"],
    "Pleural effusion": ["Effusion"],
    "Infiltration": ["Infiltration"],
    "Nodule/Mass": ["Mass", "Nodule"],
    "Pneumothorax": ["Pneumothorax"],
    "Consolidation": ["Consolidation"],
    "Pulmonary fibrosis": ["Fibrosis"],
    "Pleural thickening": ["Pleural_Thickening"],
}
VINDR_LABELS = list(VINDR_TO_NIH)


def load_vindr(roots, min_readers=2, limit=None, seed=0):
    """Image-level labels from the VinBigData competition train.csv (one row per box,
    each image read by 3 radiologists). Positive = at least `min_readers` distinct
    radiologists marked the class. `roots`: folder(s) holding the csv and the images
    (PNG/JPG, any resolution) — they may come from different Kaggle datasets."""
    roots = [roots] if isinstance(roots, str) else list(roots)

    def is_vindr_csv(p):
        try:
            return {"image_id", "class_name", "rad_id"} <= set(pd.read_csv(p, nrows=1).columns)
        except Exception:
            return False
    csvs = [p for r in roots for p in glob.glob(os.path.join(r, "**", "*.csv"), recursive=True) if is_vindr_csv(p)]
    if not csvs:
        raise FileNotFoundError(f"no csv with image_id/class_name/rad_id (VinBigData train.csv) under {roots}")
    ann = pd.read_csv(csvs[0])
    readers = ann[ann.class_name.isin(VINDR_LABELS)].groupby(["image_id", "class_name"]).rad_id.nunique()
    lab = (readers >= min_readers).unstack(fill_value=False).reindex(columns=VINDR_LABELS, fill_value=False)
    df = pd.DataFrame({"image": sorted(ann.image_id.unique())})
    df = df.join(lab.astype(np.int8), on="image").fillna(0)
    files = {}
    for r in roots:
        for ext in ("png", "jpg", "jpeg"):
            for p in glob.glob(os.path.join(r, "**", f"*.{ext}"), recursive=True):
                files.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    df["path"] = df.image.map(files)
    missing = df.path.isna().sum()
    if missing:
        print(f"[load_vindr] {missing} images without a png/jpg file, dropped")
        df = df.dropna(subset=["path"])
    if limit:
        df = df.sample(min(limit, len(df)), random_state=seed)
    df = df.reset_index(drop=True)
    df[VINDR_LABELS] = df[VINDR_LABELS].astype(np.int8)
    print(f"[load_vindr] {len(df)} images from {csvs[0]}; positives:", df[VINDR_LABELS].sum().to_dict())
    return df


def nih_to_vindr_scores(p):
    """N x 14 NIH probabilities -> N x 9 scores in VINDR_LABELS order."""
    return np.stack([p[:, [LABELS.index(n) for n in VINDR_TO_NIH[v]]].max(1) for v in VINDR_LABELS], 1)


def evaluate_labels(y, p, labels, n_boot=1000, seed=0):
    """Like evaluate() for an arbitrary label list; skips labels without positives."""
    aucs = per_label_auroc(y, p)
    out = {"mean_auroc": float(np.nanmean(aucs)), **{f"auroc_{l}": float(a) for l, a in zip(labels, aucs)}}
    if n_boot:
        rng, means = np.random.RandomState(seed), []
        for _ in range(n_boot):
            idx = rng.randint(0, len(y), len(y))
            means.append(np.nanmean(per_label_auroc(y[idx], p[idx])))
        out["ci_low"], out["ci_high"] = map(float, np.nanpercentile(means, [2.5, 97.5]))
    return out


def log_result(csv_path, **row):
    """Append one row to the shared results table (creates it on first call)."""
    row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    pd.DataFrame([row]).to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
    return row


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
