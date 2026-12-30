<div align="center">

# CXR-CropEmbed

**Frozen foundation-model embeddings + a light attention head for 14-label chest X-ray classification —
evaluated on the official NIH ChestX-ray14 split and externally on VinDr-CXR.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/runs%20on-Kaggle%20T4-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
[![Paper](https://github.com/LukeZhen/CXR-CropEmbed/actions/workflows/paper.yml/badge.svg)](paper/)

[Paper (PDF)](paper/CropEmbed_conference.pdf) · [Results](#results) · [How it works](#how-it-works) · [Reproduce](#reproduce-on-kaggle) · [Demo](#local-demo) · [Giải thích tiếng Việt](docs/GIAI_THICH_vi.md)

<img src="assets/results_overview.png" width="820" alt="Mean AUROC on NIH and VinDr for fine-tuning, MLP head and attention head">

</div>

## TL;DR

- **Encode once, train in minutes.** Chest X-rays go through a *frozen* self-supervised encoder
  ([RAD-DINO](https://huggingface.co/microsoft/rad-dino)) once; the tokens are cached and every experiment
  after that trains only a small head (< 1 M parameters, ~2.6 min on a T4).
- **The head is where the gain is.** Replacing an MLP on the global CLS token with a per-label
  **attention head over patch tokens** lifts NIH mean AUROC from **0.802 → 0.827** (3 seeds, std 0.001)
  and beats end-to-end DenseNet-121 fine-tuning (0.808) on **all 14 labels** (+0.018, paired bootstrap p < 0.001).
- **It transfers better.** Applied unchanged to 15,000 radiologist-labelled images from two Hanoi hospitals
  (VinDr-CXR), the attention head reaches **0.906** vs 0.873 for fine-tuning — the gap widens off-site.
- **Honest comparison.** Only numbers on the *official* split are compared; we do not claim state of the art
  (see [Comparison with published work](#comparison-with-published-work)).

## Results

### NIH ChestX-ray14 — official test split (25,596 images, 14 labels)

| Model | Encoder | Trainable part | Mean AUROC [95% CI] | Train time* |
|---|---|---|---|---|
| ImageNet DenseNet-121 + MLP | frozen | head | 0.747 | seconds |
| BiomedCLIP + MLP | frozen | head | 0.756 | seconds |
| RAD-DINO + MLP (CLS token) | frozen | head | 0.802 [0.797, 0.807] | 2 s |
| RAD-DINO + MLP (CLS + mean patch) | frozen | head | 0.815 [0.811, 0.819] | 2 s |
| DenseNet-121 fine-tuned end-to-end | trained | whole network | 0.808 [0.804, 0.812] | 1.9 h |
| **RAD-DINO + attention head (ours)** | frozen | head | **0.827 ± 0.001** (3 seeds) | 2.6 min |
| Ensemble: attention head + fine-tune (weight chosen on val) | — | — | 0.834 [0.830, 0.838] | — |

\* Head training only. Token extraction is a one-off cost (~2.5 h on one T4 for all 112k NIH images);
after it, every re-run (new seed, new hyper-parameter, new label set) costs minutes instead of hours.

Where the attention-head gain comes from (paired bootstrap on the same test images):

| Comparison | Δ mean AUROC | 95% CI | p |
|---|---|---|---|
| mean of patch tokens vs CLS only | +0.014 | [+0.011, +0.016] | < 0.001 |
| attention vs mean pooling | +0.011 | [+0.009, +0.013] | < 0.001 |
| attention head vs fine-tuning | +0.018 | [+0.015, +0.021] | < 0.001 |

### External validation — VinDr-CXR (15,000 images, 9 classes shared with NIH, label = ≥ 2 of 3 radiologists)

| Model | NIH test (same 9 classes) | VinDr-CXR |
|---|---|---|
| DenseNet-121 fine-tuned | 0.794 | 0.873 |
| RAD-DINO + MLP (CLS) | 0.795 | 0.878 |
| **RAD-DINO + attention head** (3 seeds) | **0.813** | **0.906 ± 0.003** |

Models are trained on NIH only and applied unchanged. VinDr scores are higher than NIH mostly because its labels are
cleaner (radiologist consensus instead of report mining), so compare rows, not columns.

### Where does each label's query look?

<img src="assets/attn_maps.png" width="820" alt="Attention of the Cardiomegaly, Effusion, Pneumothorax and Mass queries">

Each of the 14 labels owns one learned query that attends over an 8×8 grid of patch tokens. The maps are
qualitative — they show where the head pooled features from, not a lesion segmentation.

### Comparison with published work

Same official split only (CheXNet's 0.841 uses a random split and is not comparable).

| Method | Year | Training | Mean AUROC |
|---|---|---|---|
| Wang et al. (dataset paper) | 2017 | fine-tuned | 0.745 |
| Baltruschat et al. | 2019 | fine-tuned | 0.785 |
| Guendel et al. | 2018 | fine-tuned | 0.807 |
| SwinCheX | 2022 | fine-tuned | 0.810 |
| Medical MAE, ViT-S (Xiao et al.) | 2023 | fine-tuned | 0.823 |
| **This repo — frozen RAD-DINO + attention head** | 2026 | **head only** | **0.827** |
| EVA-X-S (re-run by Seelaboyina & Khan) | 2026 | fine-tuned | 0.828 |
| EVA-X-B † | 2024 | fine-tuned | 0.835 |

† The paper reports a 75k/11k/25k split; we could not confirm it is exactly `test_list.txt`.

We are on par with fully fine-tuned X-ray foundation models while training only a head, and below the
largest ones. Verify every number against the original paper before citing it.

**Second encoder.** The same heads on [CheXFound](https://huggingface.co/DIAL-RPI/CheXFound) (ViT-L/16) tokens
(`notebooks/13`, `14`): MLP on CLS 0.790, MLP on CLS + mean patch 0.803, attention head **0.818 ± 0.001** on NIH and
0.890 ± 0.006 on VinDr-CXR — still above fine-tuning, but below RAD-DINO (−0.008 NIH, −0.021 VinDr, p < 0.001).
An ensemble of the two frozen encoders reaches 0.834 (NIH) and 0.915 (VinDr-CXR).

## How it works

```mermaid
flowchart LR
    A[Chest X-ray<br/>NIH / VinDr PNG] --> B[Crop API<br/>PSPNet lung mask → box]
    A --> C[Full image]
    B --> D
    C --> D[Embedding API<br/>frozen RAD-DINO ViT-B/14<br/>518 px → CLS + 37×37 patches]
    D -->|pool to 8×8, cache .npy<br/>once| E[(Token cache<br/>N × 65 × 768)]
    E --> F[Head<br/>linear · MLP · attention]
    F --> G[14 probabilities]
    G --> H[Evaluation<br/>AUROC · bootstrap CI ·<br/>paired tests · VinDr]
```

1. **Crop API** — a lung-segmentation PSPNet (torchxrayvision, ChestX-Det) finds both lungs; their union box
   + 8 % margin is cached in `boxes.csv`. Cropping helps generic ImageNet features (+0.010 to +0.021) but not
   RAD-DINO, whose CLS embedding is nearly crop-invariant (cosine 0.994 full vs crop).
2. **Embedding API** — a frozen encoder turns each image into tokens once: `get_embedder(name)` +
   `extract_embeddings` / `extract_tokens`. Supported: ImageNet DenseNet-121, torchxrayvision CheXpert DenseNet,
   RAD-DINO, BiomedCLIP, CheXFound.
3. **Head** — trained on the cached arrays with BCE, AdamW + cosine schedule, early stopping on validation
   mean AUROC. The attention head (`AttnHead`, ML-Decoder / GLoRI style): LayerNorm → project patch tokens to
   256-d + learned positions → 14 label queries cross-attend (8 heads) → FFN → one logit per label, plus a
   linear skip from the CLS token.
4. **Evaluation** — mean and per-label AUROC with bootstrap 95 % CIs; model comparisons use a *paired*
   bootstrap on the same resampled test images; ensemble weights are chosen on validation only.

### Rules that keep the numbers honest

- **Official split.** Test = NIH `test_list.txt`; validation = 10 % of `train_val_list.txt` split **by patient**
  (asserted: no patient overlap).
- **No label leakage.** No encoder trained on NIH labels is used (e.g. torchxrayvision `all` / `nih` weights
  are excluded). RAD-DINO and CheXFound saw NIH *images* (no labels) during self-supervised pretraining; this is
  stated as a limitation.
- **Touch test once.** Every choice (epochs, ensemble weight, thresholds) is made on validation.

## Repository layout

```
CXR-CropEmbed/
├── src/cxr_api.py          # the whole method: data, crop, embedders, heads, metrics (single source of truth)
├── build_notebooks.py      # generates every Kaggle notebook from src/cxr_api.py
├── notebooks/              # 01–14, generated — edit src/ or the builder, never the .ipynb
├── demo/                   # offline Gradio app: X-ray → 14 probabilities + per-finding attention maps
├── results/                # result tables from the Kaggle runs (csv / txt)
├── assets/                 # README figures (+ the script that draws them)
├── paper/                  # LaTeX source of the paper (ieee/ 8-page, arxiv/ preprint) + compiled PDFs
├── report/                 # build scripts for the paper, figures and study material; report/figures/
└── docs/                   # Vietnamese run guide and explainer
```

## Paper

The paper is in [`paper/`](paper/): [conference version (8 pages)](paper/CropEmbed_conference.pdf) and [full preprint](paper/CropEmbed_preprint.pdf). Both LaTeX projects compile with pdfLaTeX:

```bash
cd paper/ieee && latexmk -pdf main.tex     # or: tectonic main.tex
```

GitHub Actions rebuilds both PDFs on every change to `paper/`. The LaTeX is generated from `report/build_paper_arxiv.py` with `python report/make_overleaf.py ieee public` (see [paper/README.md](paper/README.md)).

## Reproduce on Kaggle

All heavy steps run as Kaggle notebooks (GPU T4, Internet on). Input for all: the Kaggle dataset
`nih-chest-xrays/data`. Each notebook's output is attached as an input to the next.

| # | Notebook | Needs | Produces | Time (T4) |
|---|---|---|---|---|
| 01 | `01_lung_crop` | NIH | `boxes.csv` | 4.3 h |
| 02 | `02a`–`02d_embed_*` | 01 | `{encoder}_{full,crop}.npy` | ~2.3 h / view |
| 03 | `03_train_heads` | 02 | linear / MLP results | ~30 min |
| 04 | `04a` / `04b_finetune_densenet121_*` | 01 | fine-tuned checkpoints | ~1.5–2 h each |
| 05–07 | compare, analysis, VinDr | 01–04 (+ VinDr) | paired tests, operating points, external results | ~1 h each |
| 10 | `10_embed_rad_dino_tokens` | NIH | `rad_dino_tokens8_full.npy` (~11 GB) | ~2.5 h |
| 11 | `11_attn_head` | 10 (+ 06) | attention-head results, `attn_maps.png` | 35 min |
| 12 | `12_rad_dino_seeds_vindr` | 10, 11, 04a, VinDr | 3 seeds + VinDr results | ~1–1.5 h |
| 13 | `13_embed_chexfound_tokens` | NIH, VinDr | CheXFound tokens | several hours (T4 × 2) |
| 14 | `14_chexfound_vs_rad_dino` | 12, 13 | encoder comparison | ~1 h |

VinDr-CXR: the competition `train.csv` (`vinbigdata-chest-xray-abnormalities-detection`) plus any PNG/JPG
version of its train images. Set `LIMIT = 200` in the setup cell for a quick dry run. Full step-by-step guide
(Vietnamese): [`docs/README_vi.md`](docs/README_vi.md).

To change the method, edit `src/cxr_api.py` and regenerate the notebooks:

```bash
pip install -r requirements.txt
python build_notebooks.py
```

Using the API directly:

```python
import numpy as np
import cxr_api as api

nih = api.load_nih("/path/to/nih")                         # metadata + official split
emb = api.get_embedder("rad_dino", "cuda")                 # frozen encoder
api.extract_tokens(nih.df, emb, "rad_dino_tokens8.npy")    # once: N x 65 x 768, float16
T = np.load("rad_dino_tokens8.npy", mmap_mode="r")
tr, va, te = nih.index("train"), nih.index("val"), nih.index("test")
Y = nih.df[api.LABELS].to_numpy("float32")
head = api.train_attn_head(T[tr], Y[tr], T[va], Y[va])     # minutes
print(api.evaluate(Y[te], head.predict(T[te]), n_boot=1000))
```

## Local demo

An offline Gradio app runs the final model (frozen RAD-DINO + label-query attention head, `demo/lqa_head.pt`):
14 probabilities, the attention map of any chosen finding, and a grid of all 14 query maps. Start it with
`python demo/app.py` and open http://127.0.0.1:7860; `--head demo/demo_head.pt` runs the first version (lung crop +
CLS + MLP). See [`demo/README.md`](demo/README.md). It is a research demo, **not a medical device**.

## Limitations

- NIH labels are mined from radiology reports and are noisy; AUROC on NIH is a ranking metric, not a clinical one.
- Single dataset for training; external validation covers 9 of the 14 labels, and two VinDr classes have < 70 positives.
- The 8 × 8 pooling of patch tokens trades spatial detail for a cache that fits in RAM (~11 GB for 112k images).
- Hyper-parameters of the attention head were not tuned.

## Data and model licences

NIH ChestX-ray14 is public (NIH Clinical Center). VinDr-CXR is released for research use under its own terms —
**no VinDr images are included in this repository**. RAD-DINO, BiomedCLIP, CheXFound and torchxrayvision weights are
downloaded from their official sources under their own licences.

## Citation

```bibtex
@misc{cxrcropembed2026,
  title  = {CXR-CropEmbed: Frozen Foundation-Model Embeddings with a Label-Query Attention Head for Chest X-ray Classification},
  author = {Duong, Bao Loc and Hoang, Vy Khang},
  year   = {2026},
  note   = {Yuan Ze University, International Bachelor's Program for Informatics}
}
```

## Acknowledgements

RAD-DINO (Microsoft Research), CheXFound (Yang et al.), BiomedCLIP, torchxrayvision (Cohen et al.),
the NIH Clinical Center and the VinDr-CXR team (Vingroup Big Data Institute).
