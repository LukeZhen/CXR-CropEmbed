"""
Inference for the live demo: one chest X-ray in, 14 finding probabilities out.

Two kinds of checkpoint are understood:
  lqa_head.pt   final model of the paper: frozen RAD-DINO -> CLS + 8x8 pooled patch tokens -> label-query
                attention head (notebook 11 / src/cxr_api.AttnHead). Returns one attention map per finding.
  demo_head.pt  first version: lung crop (PSPNet) -> RAD-DINO CLS of the full image and the crop -> MLP head
                (notebook 08), with decision thresholds chosen on validation.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import cxr_api as api  # noqa: E402


class Predictor:
    def __init__(self, head_path=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dev_mode = head_path is None or not os.path.exists(head_path)
        if self.dev_mode:  # UI testing only: an untrained LQA head with the right shape
            ckpt = {"config": dict(d_in=768, n_patches=64, n_out=14), "grid": 8, "labels": api.LABELS,
                    "test_mean_auroc": float("nan"), "test_auroc": {}}
        else:
            ckpt = torch.load(head_path, map_location="cpu", weights_only=True)  # tensors + plain data only
        self.kind = "lqa" if "config" in ckpt else "mlp"
        self.labels = ckpt["labels"]
        self.test_auroc = ckpt.get("test_auroc", {})
        self.test_mean_auroc = ckpt.get("test_mean_auroc", float("nan"))
        if self.kind == "lqa":
            self.head = api.AttnHead(**ckpt["config"])
            self.grid = int(ckpt.get("grid", 8))
            self.thresholds = None
        else:
            self.head = api.Head(ckpt["d_in"], len(self.labels), ckpt["kind"])
            self.thresholds = np.array(ckpt["thresholds"], dtype=np.float32)
            self.cropper = api.LungCropper(self.device)
        if not self.dev_mode:
            self.head.load_state_dict(ckpt["state_dict"])
        self.head = self.head.to(self.device).eval()
        self.n_params = sum(p.numel() for p in self.head.parameters())
        self.encoder = api.RadDino(self.device)
        self.has_attention = False
        if self.kind == "mlp":
            try:  # CLS attention maps need the eager attention path
                self.encoder.model.set_attn_implementation("eager")
                self.has_attention = True
            except Exception:
                pass

    # ---- first version: crop + CLS + MLP ----------------------------------------------------------------
    @torch.no_grad()
    def _embed(self, img, want_attention=False):
        x = self.encoder.transform(img)[None].to(self.device)
        out = self.encoder.model(pixel_values=x, output_attentions=want_attention and self.has_attention)
        z = out.pooler_output.float()
        att = None
        if want_attention and self.has_attention and out.attentions is not None:
            a = out.attentions[-1][0, :, 0, 1:].mean(0).float()  # last layer, CLS -> patches, mean over heads
            g = int(round(a.numel() ** 0.5))
            if g * g == a.numel():
                att = a.reshape(g, g).cpu().numpy()
        return z, att

    @torch.no_grad()
    def _predict_mlp(self, img_u8):
        t0 = time.time()
        h, w = img_u8.shape
        mask = self.cropper.masks(self.cropper._transform(img_u8)[None])[0]
        box, ok = self.cropper.box_from_mask(mask, w, h)
        crop = api.apply_crop(img_u8, box)
        t1 = time.time()
        z_full, _ = self._embed(img_u8)
        z_crop, att = self._embed(crop, want_attention=True)
        t2 = time.time()
        probs = torch.sigmoid(self.head(torch.cat([z_full, z_crop], 1))).cpu().numpy()[0]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t3 = time.time()
        return {"probs": probs, "above": probs >= self.thresholds, "box": box, "box_ok": ok, "crop": crop,
                "lung_mask": mask, "attention": att,
                "ms": {"crop": 1000 * (t1 - t0), "embed": 1000 * (t2 - t1), "head": 1000 * (t3 - t2),
                       "total": 1000 * (t3 - t0)}}

    # ---- final model: tokens + label-query attention head -----------------------------------------------
    @torch.no_grad()
    def _predict_lqa(self, img_u8):
        t0 = time.time()
        x = self.encoder.transform(img_u8)[None].to(self.device)
        tok = self.encoder.tokens(x, grid=self.grid)               # 1 x 65 x 768: CLS + 8x8 pooled patches
        if self.device == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        logits, w = self.head(tok, return_attn=True)                # w: 1 x 14 x 64 (mean over heads)
        probs = torch.sigmoid(logits)[0].cpu().numpy()
        if self.device == "cuda":
            torch.cuda.synchronize()
        t2 = time.time()
        maps = w[0].reshape(len(self.labels), self.grid, self.grid).cpu().numpy()
        return {"probs": probs, "maps": maps,
                "ms": {"embed": 1000 * (t1 - t0), "head": 1000 * (t2 - t1), "total": 1000 * (t2 - t0)}}

    def predict(self, img_u8):
        """img_u8: HxW uint8 grayscale. Returns a dict with probabilities (+ maps or box) and timings."""
        return self._predict_lqa(img_u8) if self.kind == "lqa" else self._predict_mlp(img_u8)


def attention_overlay(crop_u8, att, alpha=0.45):
    """First version: RGB uint8 image, the lung crop with the CLS-attention map on top."""
    rgb = np.repeat(crop_u8[..., None], 3, axis=2).astype(np.float32)
    if att is None:
        return rgb.astype(np.uint8)
    # DINOv2-style ViTs park a lot of attention on a few "artifact" tokens (often image corners);
    # normalise by percentiles so those outliers don't flatten the rest of the map
    lo, hi = np.percentile(att, 50), np.percentile(att, 98)
    att = np.clip((att - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)
    a = torch.from_numpy(att)[None, None]
    a = F.interpolate(a, size=crop_u8.shape, mode="bilinear", align_corners=False)[0, 0].numpy()
    heat = np.stack([0.27 + 0.73 * a ** 1.5, 0.0 + 0.9 * a, 0.33 + 0.2 * (1 - a)], -1) * 255
    return ((1 - alpha * a[..., None]) * rgb + alpha * a[..., None] * heat).clip(0, 255).astype(np.uint8)


def query_overlay(img_u8, map8, alpha=0.45):
    """Final model: RGB uint8 image, one finding's 8x8 query attention upsampled onto the X-ray (jet ramp)."""
    import matplotlib.cm as cm
    a = torch.from_numpy(np.asarray(map8, np.float32))[None, None]
    a = F.interpolate(a, size=img_u8.shape, mode="bilinear", align_corners=False)[0, 0].numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    heat = cm.jet(a)[..., :3] * 255
    rgb = np.repeat(img_u8[..., None], 3, axis=2).astype(np.float32)
    return ((1 - alpha) * rgb + alpha * heat).clip(0, 255).astype(np.uint8)
