"""
Generates the Kaggle notebooks in notebooks/ from src/cxr_api.py, so the API code has a
single source of truth. Each notebook starts with `%%writefile cxr_api.py` + the module.

    python build_notebooks.py
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
API_SRC = open(os.path.join(HERE, "src", "cxr_api.py"), encoding="utf-8").read()
NB_DIR = os.path.join(HERE, "notebooks")

PIP = "!pip install -q torchxrayvision open_clip_torch"

SETUP = '''import glob, os, time, numpy as np, pandas as pd, torch
import cxr_api as api

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working"
# NIH ChestX-ray14 on Kaggle: add the dataset "nih-chest-xrays/data" as input
NIH_ROOT = os.path.dirname(glob.glob("/kaggle/input/**/Data_Entry_2017*.csv", recursive=True)[0])
LIMIT = None  # e.g. 200 for a quick dry run
nih = api.load_nih(NIH_ROOT, limit=LIMIT)
print(DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")'''

LOAD_BOXES = '''# boxes.csv = output of 01_lung_crop (add that notebook's output as an input)
boxes_df = pd.read_csv(glob.glob("/kaggle/input/**/boxes.csv", recursive=True)[0])
boxes = api.boxes_array(nih.df, boxes_df)'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def header(title, body):
    return [md(f"# {title}\n\n{body}"),
            md("## 0. API module + setup"),
            code("%%writefile cxr_api.py\n" + API_SRC),
            code(PIP),
            code(SETUP)]


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    os.makedirs(NB_DIR, exist_ok=True)
    nbf.write(nb, os.path.join(NB_DIR, name))
    print("wrote", name)


# ---- 01: crop API ---------------------------------------------------------------------
write("01_lung_crop.ipynb", header(
    "01 — Crop API: lung ROI boxes for all NIH images",
    "Runs the torchxrayvision ChestX-Det PSPNet once over all 112k images and caches one "
    "lung bounding box per image to `boxes.csv`. Every later notebook reuses these boxes "
    "instead of re-running segmentation. GPU: T4/P100, ~1–1.5 h. Internet: ON.") + [
    md("## 1. Compute boxes"),
    code('''cropper = api.LungCropper(DEVICE)
boxes_df = cropper.boxes_for(nih.df, batch_size=32, num_workers=4, out_csv=f"{OUT}/boxes.csv")
area = ((boxes_df.x1 - boxes_df.x0) * (boxes_df.y1 - boxes_df.y0)) / 1024**2
print("fallback rate", 1 - boxes_df.ok.mean(), "| box area / image area:", area.describe().round(3).to_dict())'''),
    md("## 2. Visual QC — check boxes cover both lungs incl. costophrenic angles"),
    code('''import matplotlib.pyplot as plt, matplotlib.patches as pa
sample = boxes_df.sample(12, random_state=0)
fig, axs = plt.subplots(3, 4, figsize=(16, 12))
for ax, (_, r) in zip(axs.flat, sample.iterrows()):
    ax.imshow(api.read_xray(nih.df.set_index("image").path[r.image]), cmap="gray")
    ax.add_patch(pa.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec="lime" if r.ok else "red", lw=2))
    ax.set_title(r.image, fontsize=8); ax.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/crop_qc.png", dpi=80)'''),
])

# ---- 02: embedding API, one notebook per backbone -------------------------------------
EMB_NOTES = {
    "imagenet_densenet121": "Generic ImageNet DenseNet-121 (same backbone as CheXNet) — tells us how much a *CXR-specific* encoder adds.",
    "xrv_chex": "torchxrayvision DenseNet-121 supervised on CheXpert only (no NIH labels).",
    "rad_dino": "Microsoft RAD-DINO, DINOv2 ViT-B/14 self-supervised on ~880k CXRs (incl. NIH images, no labels). 518px — slowest.",
    "biomedclip": "Microsoft BiomedCLIP ViT-B/16, CLIP-trained on PubMed figures.",
}
for i, (name, note) in enumerate(EMB_NOTES.items()):
    write(f"02{'abcd'[i]}_embed_{name}.ipynb", header(
        f"02{'abcd'[i]} — Embedding API: `{name}`",
        f"{note}\n\nExtracts frozen embeddings for every image, twice: **full** image and "
        "**lung crop** (from `boxes.csv`). Output: `{name}_full.npy`, `{name}_crop.npy` "
        "(float16, row order = `nih.df`). Re-running after a timeout skips finished views. "
        "Inputs: NIH dataset + output of 01. Internet: ON.") + [
        md("## 1. Extract"),
        code(LOAD_BOXES),
        code(f'''emb = api.get_embedder("{name}", DEVICE)
t0 = time.time()
paths = api.extract_embeddings(nih.df, emb, boxes, out_dir=OUT, batch_size=64, num_workers=4)
nih.df[["image", "split"]].to_csv(f"{{OUT}}/index.csv", index=False)  # row order, for sanity checks
print(paths, f"{{(time.time() - t0) / 60:.1f}} min")'''),
    ])

# ---- 03: heads on cached embeddings --------------------------------------------------
write("03_train_heads.ipynb", header(
    "03 — Train classification heads on cached embeddings",
    "Inputs: NIH dataset + outputs of all 02 notebooks. For each backbone × view "
    "(full / crop / full+crop concat) × head (linear / MLP): train on train split, "
    "select on val mean AUROC, report test AUROC with 1000-sample bootstrap 95% CI. "
    "Minutes per config; GPU optional.") + [
    md("## 1. Load cached embeddings"),
    code('''Y = nih.df[api.LABELS].to_numpy(np.float32)
tr, va, te = nih.index("train"), nih.index("val"), nih.index("test")
files = {os.path.basename(p)[:-4]: p for p in glob.glob("/kaggle/input/**/*_full.npy", recursive=True)
         + glob.glob("/kaggle/input/**/*_crop.npy", recursive=True)}
backbones = sorted({k.rsplit("_", 1)[0] for k in files})
print(backbones)
rows = nih.df.row.to_numpy()  # cached files hold every NIH image; pick this run's rows
for idx_csv in glob.glob("/kaggle/input/**/index.csv", recursive=True):
    assert (pd.read_csv(idx_csv).image.values[rows] == nih.df.image.values).all(), f"row order mismatch: {idx_csv}"'''),
    md("## 2. Train + evaluate all configs"),
    code('''RESULTS = f"{OUT}/results_heads.csv"
preds = {}
for bb in backbones:
    full = np.asarray(np.load(files[f"{bb}_full"], mmap_mode="r")[rows], dtype=np.float32)
    crop = np.asarray(np.load(files[f"{bb}_crop"], mmap_mode="r")[rows], dtype=np.float32)
    for view, X in [("full", full), ("crop", crop), ("full+crop", np.concatenate([full, crop], 1))]:
        for kind in ["linear", "mlp"]:
            print(f"== {bb} / {view} / {kind}")
            t0 = time.time()
            head = api.train_head(X[tr], Y[tr], X[va], Y[va], kind=kind, device=DEVICE, verbose=False)
            secs = time.time() - t0
            p = head.predict(X[te]); preds[(bb, view, kind)] = p
            m = api.evaluate(Y[te], p, n_boot=1000)
            api.log_result(RESULTS, method=f"{bb}+{kind}", backbone=bb, view=view, head=kind,
                           val_mean_auroc=head.best_val, train_seconds=round(secs, 1), **m)
            print(f"   test mAUROC {m['mean_auroc']:.4f} [{m['ci_low']:.4f}, {m['ci_high']:.4f}]  {secs:.0f}s")
np.savez_compressed(f"{OUT}/test_preds_heads.npz", **{"|".join(k): v for k, v in preds.items()})
pd.read_csv(RESULTS).sort_values("mean_auroc", ascending=False)[["method", "view", "mean_auroc", "ci_low", "ci_high", "train_seconds"]]'''),
])

# ---- 04: end-to-end fine-tuning baseline ----------------------------------------------
for view in ["full", "crop"]:
    write(f"04{'ab'[view == 'crop']}_finetune_densenet121_{view}.ipynb", header(
        f"04 — Baseline: end-to-end DenseNet-121 fine-tuning ({view} image)",
        "CheXNet-style baseline (ImageNet DenseNet-121, all layers trained, 224px, BCE, "
        "Adam, val-AUROC model selection) on the same official split — the conventional "
        "approach the API pipeline is compared against. ~8 epochs, ~1–1.5 h on T4. "
        + ("Uses lung-crop boxes from 01 (add its output as input)." if view == "crop" else "")) + [
        md("## 1. Train"),
        code(LOAD_BOXES if view == "crop" else "boxes = None"),
        code(f'''t0 = time.time()
p_test, best_val, hist = api.finetune_densenet(nih, boxes, epochs=8, batch_size=48, num_workers=4,
                                               device=DEVICE, ckpt=f"{{OUT}}/densenet121_{view}.pth")
secs = time.time() - t0
m = api.evaluate(nih.labels("test"), p_test, n_boot=1000)
api.log_result(f"{{OUT}}/results_finetune.csv", method="densenet121_finetune", backbone="imagenet_densenet121",
               view="{view}", head="end2end", val_mean_auroc=best_val, train_seconds=round(secs, 1), **m)
np.save(f"{{OUT}}/test_preds_finetune_{view}.npy", p_test)
print(f"test mAUROC {{m['mean_auroc']:.4f}} [{{m['ci_low']:.4f}}, {{m['ci_high']:.4f}}]  {{secs / 60:.0f}} min", hist)'''),
    ])

# ---- 05: comparison ----------------------------------------------------------------
write("05_compare.ipynb", [
    md("""# 05 — Comparison table + figures for the report

Inputs: outputs of 03 and 04a/04b. Published numbers are on the **same official NIH test
split** — re-check each value against the original paper before quoting it."""),
    code('''import glob, numpy as np, pandas as pd, matplotlib.pyplot as plt
LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
          "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
ours = pd.concat([pd.read_csv(p) for p in glob.glob("/kaggle/input/**/results_*.csv", recursive=True)])
ours = ours.sort_values("timestamp").drop_duplicates(["method", "view"], keep="last")
published = pd.DataFrame([
    ("Wang et al. 2017 (ResNet-50, CVPR)", 0.745),
    ("Baltruschat et al. 2019 (ResNet-101-large-meta, Sci. Rep.)", 0.785),
    ("Guendel et al. 2018 (DNetLoc, DenseNet-121)", 0.807),
], columns=["method", "mean_auroc"]).assign(view="full", head="published")
table = pd.concat([ours, published], ignore_index=True).sort_values("mean_auroc", ascending=False)
table[["method", "view", "head", "mean_auroc", "ci_low", "ci_high", "train_seconds"]].round(4)'''),
    md("## Crop vs full, per backbone"),
    code('''piv = ours[ours["head"] != "end2end"].pivot_table(index="method", columns="view", values="mean_auroc")
ft = ours[ours["head"] == "end2end"].set_index("view").mean_auroc.rename("densenet121_finetune")
ax = pd.concat([piv, ft.to_frame().T]).plot.barh(figsize=(9, 7))
ax.set_xlim(0.65, None); ax.set_xlabel("test mean AUROC (official split)")
plt.tight_layout(); plt.savefig("/kaggle/working/crop_vs_full.png", dpi=120)'''),
    md("## Per-label AUROC: best API config vs fine-tuning baseline"),
    code('''best = ours[ours["head"] != "end2end"].sort_values("mean_auroc").iloc[-1]
ft_best = ours[ours["head"] == "end2end"].sort_values("mean_auroc").iloc[-1]
per = pd.DataFrame({f"{best['method']} ({best['view']})": [best[f"auroc_{l}"] for l in LABELS],
                    f"finetune ({ft_best['view']})": [ft_best[f"auroc_{l}"] for l in LABELS]}, index=LABELS)
per.to_csv("/kaggle/working/per_label_auroc.csv"); per.round(3)'''),
])

# ---- shared snippets for 06/07 -------------------------------------------------------
LOAD_EMB = '''def emb(name, view):
    # cached files hold every NIH image; nih.df.row picks this run's rows (all of them unless LIMIT)
    X = np.load(glob.glob(f"/kaggle/input/**/{name}_{view}.npy", recursive=True)[0], mmap_mode="r")
    return np.asarray(X[nih.df.row.to_numpy()], dtype=np.float32)

def emb_view(name, view):
    return np.concatenate([emb(name, "full"), emb(name, "crop")], 1) if view == "full+crop" else emb(name, view)

def ckpt(view):
    return glob.glob(f"/kaggle/input/**/densenet121_{view}.pth", recursive=True)[0]

Y = nih.df[api.LABELS].to_numpy(np.float32)
tr, va, te = nih.index("train"), nih.index("val"), nih.index("test")'''

# ---- 06: significance, operating points, cosine -------------------------------------
write("06_analysis.ipynb", header(
    "06 — Analysis: paired significance, sensitivity/specificity, crop-invariance",
    "Inputs: NIH dataset + outputs of 01, 02a–02d, 04a, 04b. GPU (only for the fine-tuned "
    "DenseNet val/test inference, ~20 min); the rest is CPU-light.\n\n"
    "1. **Cosine full vs crop** per backbone — tests the hypothesis that RAD-DINO's CLS is "
    "crop-invariant (why crop changed nothing for it).\n"
    "2. **Val + test predictions** for the key configs (heads re-trained with the same seed "
    "as 03; fine-tuned DenseNets re-run from their checkpoints).\n"
    "3. **Paired bootstrap** on the same test images → is a difference real?\n"
    "4. **Sensitivity / specificity / PPV / F1 / accuracy** at a val-chosen threshold.") + [
    code(LOAD_BOXES),
    code(LOAD_EMB),
    md("## 1. Is the crop embedding just the full embedding again?"),
    code('''cos = {}
for bb in ["imagenet_densenet121", "xrv_chex", "rad_dino", "biomedclip"]:
    c = api.rowwise_cosine(emb(bb, "full"), emb(bb, "crop"))
    cos[bb] = pd.Series(c).describe(percentiles=[.05, .5, .95])
cos = pd.DataFrame(cos).T.round(3); cos.to_csv(f"{OUT}/cosine_full_vs_crop.csv"); cos'''),
    md("## 2. Val + test predictions for the configs we compare"),
    code('''CONFIGS = [  # (backbone, view, head)
    ("rad_dino", "full+crop", "mlp"), ("rad_dino", "full", "mlp"), ("rad_dino", "crop", "mlp"),
    ("rad_dino", "full+crop", "linear"), ("rad_dino", "full", "linear"),
    ("biomedclip", "full+crop", "mlp"),
    ("imagenet_densenet121", "full", "mlp"), ("imagenet_densenet121", "crop", "mlp"),
    ("imagenet_densenet121", "full", "linear"), ("imagenet_densenet121", "crop", "linear"),
]
P = {}  # name -> (p_val, p_test)
for bb, view, kind in CONFIGS:
    X = emb_view(bb, view)
    head = api.train_head(X[tr], Y[tr], X[va], Y[va], kind=kind, device=DEVICE, verbose=False)
    P[f"{bb}+{kind} ({view})"] = (head.predict(X[va]), head.predict(X[te]))
    print(f"{bb}+{kind} ({view}): test mAUROC {api.evaluate(Y[te], P[f'{bb}+{kind} ({view})'][1])['mean_auroc']:.4f}")
for view in ["full", "crop"]:
    model = api.build_densenet(ckpt(view), DEVICE)
    b = boxes if view == "crop" else None
    pv = api.predict_densenet(model, nih.df.path.iloc[va], None if b is None else b[va], device=DEVICE)
    pt = api.predict_densenet(model, nih.df.path.iloc[te], None if b is None else b[te], device=DEVICE)
    P[f"finetune ({view})"] = (pv, pt)
    print(f"finetune ({view}): test mAUROC {api.evaluate(Y[te], pt)['mean_auroc']:.4f}")
np.savez_compressed(f"{OUT}/preds_val_test.npz", **{f"{k}|{s}": v[i] for k, v in P.items() for i, s in enumerate(["val", "test"])})'''),
    md("## 3. Paired bootstrap (A − B, same resampled test images)"),
    code('''PAIRS = [
    ("finetune (full)", "rad_dino+mlp (full+crop)", "RQ3: fine-tune vs best API head"),
    ("finetune (crop)", "finetune (full)", "RQ1: crop for fine-tuning"),
    ("imagenet_densenet121+mlp (crop)", "imagenet_densenet121+mlp (full)", "RQ1: crop, generic MLP"),
    ("imagenet_densenet121+linear (crop)", "imagenet_densenet121+linear (full)", "RQ1: crop, generic linear"),
    ("rad_dino+mlp (crop)", "rad_dino+mlp (full)", "RQ1: crop, RAD-DINO"),
    ("rad_dino+mlp (full+crop)", "rad_dino+mlp (full)", "concat gain, MLP"),
    ("rad_dino+linear (full+crop)", "rad_dino+linear (full)", "concat gain, linear"),
    ("rad_dino+mlp (full+crop)", "biomedclip+mlp (full+crop)", "RQ2: RAD-DINO vs BiomedCLIP"),
]
rows = []
for a, b, q in PAIRS:
    r = api.paired_bootstrap(Y[te], P[a][1], P[b][1], n_boot=1000)
    rows.append({"question": q, "A": a, "B": b, **r})
    print(f"{q:38s} diff {r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] p={r['p_value']:.3f}")
sig = pd.DataFrame(rows); sig.to_csv(f"{OUT}/paired_bootstrap.csv", index=False); sig.round(4)'''),
    md("## 4. Operating-point metrics (threshold = max F1 on val)\n\n"
       "Accuracy is reported only for completeness — with prevalences of 0.2–20% it is "
       "dominated by true negatives; read sensitivity / specificity / F1 instead."),
    code('''ops = {}
for name in ["finetune (full)", "rad_dino+mlp (full+crop)"]:
    ops[name] = api.threshold_metrics(Y[va], P[name][0], Y[te], P[name][1], rule="f1")
    ops[name].to_csv(f"{OUT}/operating_point_{name.split()[0].replace('+', '_')}.csv")
pd.concat(ops, axis=1).round(3)'''),
])

# ---- 07: external validation on VinDr-CXR --------------------------------------------
write("07_external_vindr.ipynb", header(
    "07 — External validation on VinDr-CXR (Vietnam)",
    "Models trained only on NIH (USA) are applied unchanged to VinDr-CXR images from two "
    "Hanoi hospitals, labelled by radiologists. 9 classes overlap with NIH "
    "(`api.VINDR_TO_NIH`; NIH Mass/Nodule → VinDr Nodule/Mass via max). Positive = ≥2 of the "
    "3 readers marked the class.\n\n"
    "**Inputs**: NIH dataset; outputs of 01 (NIH boxes), 02c (RAD-DINO NIH embeddings, to re-train the head), "
    "04a and 04b (fine-tuned checkpoints); the competition data "
    "`vinbigdata-chest-xray-abnormalities-detection` (for `train.csv`; join the competition "
    "once to get access) **plus a PNG/JPG version of its train images** (any resolution — "
    "search Kaggle datasets for \"vinbigdata png\"). DICOMs are not read. GPU, Internet ON, "
    "~1 h for 15k images.") + [
    md("## 1. VinDr labels + images"),
    code('''# search every input: the csv is found by its columns, images by image_id, so NIH files are ignored
VINDR_ROOTS = ["/kaggle/input"]
vin = api.load_vindr(VINDR_ROOTS, min_readers=2, limit=LIMIT)
Yv = vin[api.VINDR_LABELS].to_numpy(np.float32)
vin[api.VINDR_LABELS].mean().round(4)'''),
    md("## 2. QC — images must be dark lungs on a light body (not inverted MONOCHROME1)"),
    code('''import matplotlib.pyplot as plt
fig, axs = plt.subplots(2, 6, figsize=(18, 6))
for ax, p in zip(axs.flat, vin.path.sample(12, random_state=0)):
    ax.imshow(api.read_xray(p), cmap="gray"); ax.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/vindr_qc.png", dpi=70)'''),
    md("## 3. Crop API + Embedding API on VinDr (same calls as for NIH)"),
    code('''vbox_df = api.LungCropper(DEVICE).boxes_for(vin, batch_size=32, num_workers=4, out_csv=f"{OUT}/vindr_boxes.csv")
vboxes = api.boxes_array(vin, vbox_df)
rd = api.get_embedder("rad_dino", DEVICE)
api.extract_embeddings(vin, rd, vboxes, out_dir=f"{OUT}/vindr_emb", batch_size=64, num_workers=4)
Xv = np.concatenate([np.load(f"{OUT}/vindr_emb/rad_dino_full.npy"), np.load(f"{OUT}/vindr_emb/rad_dino_crop.npy")], 1).astype(np.float32)
del rd; torch.cuda.empty_cache()'''),
    md("## 4. Predict with NIH-trained models"),
    code(LOAD_EMB),
    code(LOAD_BOXES),
    code('''X = emb_view("rad_dino", "full+crop")
head = api.train_head(X[tr], Y[tr], X[va], Y[va], kind="mlp", device=DEVICE, verbose=False)
PRED = {"rad_dino+mlp (full+crop)": (head.predict(X[te]), head.predict(Xv))}
for view in ["full", "crop"]:
    model = api.build_densenet(ckpt(view), DEVICE)
    b = boxes if view == "crop" else None
    PRED[f"finetune ({view})"] = (
        api.predict_densenet(model, nih.df.path.iloc[te], None if b is None else b[te], device=DEVICE),
        api.predict_densenet(model, vin.path, vboxes if view == "crop" else None, device=DEVICE))'''),
    md("## 5. NIH test vs VinDr on the same 9 classes"),
    code('''Yte9 = api.nih_to_vindr_scores(Y[te])  # NIH labels mapped the same way (Mass|Nodule -> Nodule/Mass)
rows = []
for name, (p_nih, p_vin) in PRED.items():
    for ds, y, p in [("NIH test", Yte9, api.nih_to_vindr_scores(p_nih)), ("VinDr-CXR", Yv, api.nih_to_vindr_scores(p_vin))]:
        m = api.evaluate_labels(y, p, api.VINDR_LABELS, n_boot=1000)
        rows.append({"method": name, "dataset": ds, **m})
        api.log_result(f"{OUT}/results_external.csv", method=name, dataset=ds, **m)
ext = pd.DataFrame(rows)
ext.pivot_table(index="method", columns="dataset", values="mean_auroc").assign(
    drop=lambda d: d["VinDr-CXR"] - d["NIH test"]).round(4)'''),
    code('''per = ext.set_index(["method", "dataset"])[[f"auroc_{l}" for l in api.VINDR_LABELS]].T
per.index = api.VINDR_LABELS
per.to_csv(f"{OUT}/external_per_label.csv"); per.round(3)'''),
    code('''if len(PRED) > 1:  # paired: is the API head's drop different from fine-tuning's on VinDr?
    p9 = {k: api.nih_to_vindr_scores(v[1]) for k, v in PRED.items()}
    print(api.paired_bootstrap(Yv, p9["finetune (full)"], p9["rad_dino+mlp (full+crop)"], n_boot=1000))'''),
])

# ---- 08: export the demo head ----------------------------------------------------------
write("08_export_demo.ipynb", header(
    "08 — Export the demo model",
    "Re-trains the best frozen-encoder configuration (RAD-DINO + MLP head, full+crop view, same seed as 03/06), "
    "picks one decision threshold per label on the validation set (max F1), and exports what the local demo app "
    "needs: `demo_head.pt` (a few MB) and `demo_samples/` — 10 public NIH test images with their NIH labels. "
    "Inputs: NIH dataset + output of 02c. A few minutes; GPU optional.") + [
    code(LOAD_EMB),
    md("## 1. Train the head and choose thresholds on validation"),
    code('''X = emb_view("rad_dino", "full+crop")
head = api.train_head(X[tr], Y[tr], X[va], Y[va], kind="mlp", device=DEVICE, verbose=False)
p_va, p_te = head.predict(X[va]), head.predict(X[te])
m = api.evaluate(Y[te], p_te)
ops = api.threshold_metrics(Y[va], p_va, Y[te], p_te, rule="f1")
print(f"test mean AUROC {m['mean_auroc']:.4f}  (03/06 reported 0.802)")
ops.round(3)'''),
    md("## 2. Save `demo_head.pt`"),
    code('''head.cpu()
torch.save({"state_dict": head.state_dict(), "d_in": X.shape[1], "kind": "mlp", "encoder": "rad_dino",
            "view": "full+crop", "labels": api.LABELS,
            "thresholds": [float(ops.loc[l, "threshold"]) for l in api.LABELS],
            "test_mean_auroc": m["mean_auroc"],
            "test_auroc": {l: m[f"auroc_{l}"] for l in api.LABELS}}, f"{OUT}/demo_head.pt")
print(os.path.getsize(f"{OUT}/demo_head.pt") / 1e6, "MB")'''),
    md("## 3. Sample images for the demo (public NIH test images, chosen at random — not cherry-picked)"),
    code('''import shutil
rng = np.random.RandomState(0)
test = nih.df.iloc[te].reset_index(drop=True)
picks = []
for lab in ["Cardiomegaly", "Effusion", "Pneumothorax", "Mass", "Atelectasis", "Emphysema", "Nodule", "Infiltration"]:
    cand = test.index[(test[lab] == 1) & (~test.index.isin(picks))]
    if len(cand):
        picks.append(int(rng.choice(cand)))
none = test.index[(test[api.LABELS].sum(1) == 0) & (~test.index.isin(picks))]
picks += [int(i) for i in rng.choice(none, min(2, len(none)), replace=False)]
os.makedirs(f"{OUT}/demo_samples", exist_ok=True)
rows = []
for i in picks:
    r = test.loc[i]
    shutil.copy(r.path, f"{OUT}/demo_samples/{r.image}")
    found = [l for l in api.LABELS if r[l] == 1]
    rows.append({"image": r.image, "nih_labels": "|".join(found) if found else "No Finding"})
pd.DataFrame(rows).to_csv(f"{OUT}/demo_samples/samples.csv", index=False)
pd.DataFrame(rows)'''),
])

# ---- 09: VinDr sample set for the demo -------------------------------------------------
write("09_export_vindr_samples.ipynb", [
    md("# 09 — VinDr-CXR test images for the demo\n\n"
       "Exports ~50 VinDr-CXR images (two Hanoi hospitals) with their radiologist labels, for testing the local "
       "demo on data the model has never seen (NIH-trained head; RAD-DINO was not pretrained on VinDr). Sampled "
       "at random with a fixed seed — 35 images with at least one of the 9 shared findings (every class covered "
       "where possible) and 15 with none of them. Positive = at least 2 of the 3 radiologists marked the class.\n\n"
       "**Inputs**: the VinDr PNG dataset (xhlulu, 1024 px) + your uploaded `train.csv` dataset. No NIH, no GPU, "
       "Internet not needed. VinDr is licensed for research use: show the images in the demo, do not publish them."),
    code("%%writefile cxr_api.py\n" + API_SRC),
    code('''import os, shutil, numpy as np, pandas as pd
import cxr_api as api
OUT = "/kaggle/working"
vin = api.load_vindr(["/kaggle/input"], min_readers=2)
L = api.VINDR_LABELS
vin[L].sum()'''),
    code('''rng = np.random.RandomState(0)
N_POS, N_NEG, PER_CLASS = 35, 15, 2
pos = vin[vin[L].sum(1) > 0]
neg = vin[vin[L].sum(1) == 0]
picked = []
for lab in L:                                   # cover every class first (rare ones like Pneumothorax too)
    cand = pos[(pos[lab] == 1) & (~pos.image.isin(picked))].image.values
    picked += list(rng.choice(cand, min(PER_CLASS, len(cand)), replace=False))
rest = pos[~pos.image.isin(picked)].image.values
picked += list(rng.choice(rest, max(0, N_POS - len(picked)), replace=False))
picked += list(rng.choice(neg.image.values, N_NEG, replace=False))
sel = vin.set_index("image").loc[picked].reset_index()
os.makedirs(f"{OUT}/vindr_samples", exist_ok=True)
for r in sel.itertuples():
    shutil.copy(r.path, f"{OUT}/vindr_samples/{r.image}.png")
sel["labels"] = sel[L].apply(lambda s: "|".join(l for l in L if s[l] == 1) or "No finding (9 classes)", axis=1)
sel["image"] = sel.image + ".png"
sel["source"] = "VinDr-CXR (radiologists, >= 2 of 3)"
sel[["image", "source", "labels"] + L].to_csv(f"{OUT}/vindr_samples/samples.csv", index=False)
print(len(sel), "images;", sel[L].sum().to_dict())
sel[["image", "labels"]].head(10)'''),
])

# ---- 10: RAD-DINO patch tokens ----------------------------------------------------------
TOKENS_FILE = "rad_dino_tokens8_full.npy"
write("10_embed_rad_dino_tokens.ipynb", header(
    "10 — Embedding API: RAD-DINO patch tokens",
    "02c cached only RAD-DINO's CLS token (one 768-d vector per image). The attention head in 11 needs the "
    "**patch tokens** too: one 768-d vector per 14x14-pixel patch (37x37 grid at 518 px). They are average-pooled "
    f"to 8x8 and stored with the CLS token as `{TOKENS_FILE}` (112k x 65 x 768, float16, ~11 GB, row order = "
    "`nih.df`). Full image only — crop changed nothing for RAD-DINO (06: cosine 0.994, p = 0.44). "
    "Inputs: NIH dataset. GPU T4, ~2.5 h (same cost as one 02c view). Internet: ON.") + [
    md("## 1. Extract"),
    code(f'''emb = api.get_embedder("rad_dino", DEVICE)
t0 = time.time()
path = api.extract_tokens(nih.df, emb, f"{{OUT}}/{TOKENS_FILE}", grid=8, batch_size=32, num_workers=4)
nih.df[["image", "split"]].to_csv(f"{{OUT}}/index.csv", index=False)  # row order, checked in 11
print(path, np.load(path, mmap_mode="r").shape, f"{{(time.time() - t0) / 60:.1f}} min")'''),
])

# ---- 11: attention head over patch tokens ----------------------------------------------
write("11_attn_head.ipynb", header(
    "11 — Attention head over RAD-DINO patch tokens",
    "The 03 heads see only the CLS token, which squeezes the whole image into one vector — a likely reason the "
    "frozen head loses to fine-tuning on small-lesion findings (Emphysema, Hernia). Here each of the 14 labels gets "
    "a learned query that cross-attends to the 64 pooled patch tokens (ML-Decoder / CheXFound-GLoRI style), plus a "
    "linear skip from CLS. The backbone stays frozen, so this is still a cached-embedding head.\n\n"
    "Compared on the **same token file** (so only the head differs): MLP on CLS (= the 03 setup), MLP on "
    "[CLS, mean of patch tokens] (DINOv2 linear-eval style), and the attention head. All settings are chosen on "
    "val; test is touched once.\n\n"
    "**Inputs**: NIH dataset + output of 10. Optional: output of 06 (`preds_val_test.npz`) to compare with "
    "fine-tuning and to try a val-weighted ensemble. ~15 GB RAM for the tokens; GPU T4, ~15–30 min.") + [
    md("## 1. Load cached tokens"),
    code(f'''Y = nih.df[api.LABELS].to_numpy(np.float32)
tr, va, te = nih.index("train"), nih.index("val"), nih.index("test")
rows = nih.df.row.to_numpy()
tok_path = glob.glob("/kaggle/input/**/{TOKENS_FILE}", recursive=True)[0]
idx = pd.read_csv(os.path.join(os.path.dirname(tok_path), "index.csv"))
assert (idx.image.values[rows] == nih.df.image.values).all(), "row order mismatch between 10 and this run"
Tm = np.load(tok_path, mmap_mode="r")
T = {{s: np.asarray(Tm[rows[ix]]) for s, ix in [("train", tr), ("val", va), ("test", te)]}}
GRID = int(round((Tm.shape[1] - 1) ** 0.5))
print(Tm.shape, {{s: v.shape for s, v in T.items()}}, f"{{sum(v.nbytes for v in T.values()) / 1e9:.1f}} GB in RAM")'''),
    md("## 2. Baselines on the same tokens: MLP on CLS, MLP on [CLS, mean patch]"),
    code('''RESULTS = f"{OUT}/results_attn.csv"
P = {}  # name -> (p_val, p_test)

def report(name, head_kind, p_val, p_test, val_auc, secs):
    P[name] = (p_val, p_test)
    m = api.evaluate(Y[te], p_test, n_boot=1000)
    api.log_result(RESULTS, method=name, backbone="rad_dino", view="full", head=head_kind,
                   val_mean_auroc=val_auc, train_seconds=round(secs, 1), **m)
    print(f"{name:42s} test mAUROC {m['mean_auroc']:.4f} [{m['ci_low']:.4f}, {m['ci_high']:.4f}]  {secs:.0f}s")

feats = {
    "cls": lambda t: t[:, 0].astype(np.float32),
    "cls+meanpatch": lambda t: np.concatenate([t[:, 0].astype(np.float32), t[:, 1:].mean(1, dtype=np.float32)], 1),
}
for fname, f in feats.items():
    X = {s: f(v) for s, v in T.items()}
    t0 = time.time()
    head = api.train_head(X["train"], Y[tr], X["val"], Y[va], kind="mlp", device=DEVICE, verbose=False)
    report(f"rad_dino+mlp {fname} (full)", "mlp", head.predict(X["val"]), head.predict(X["test"]),
           head.best_val, time.time() - t0)
print("03 reported rad_dino+mlp (full) = 0.8014 — the CLS row above should match it closely.")'''),
    md("## 3. Attention head"),
    code('''t0 = time.time()
attn = api.train_attn_head(T["train"], Y[tr], T["val"], Y[va], device=DEVICE)
secs = time.time() - t0
report("rad_dino+attn (full)", "attn", attn.predict(T["val"]), attn.predict(T["test"]), attn.best_val, secs)
torch.save({"state_dict": {k: v.cpu() for k, v in attn.state_dict().items()}, "config": attn.config,
            "grid": GRID, "encoder": "rad_dino", "view": "full", "labels": api.LABELS}, f"{OUT}/attn_head.pt")'''),
    md("## 4. Optional: fine-tuning predictions from 06 + val-weighted ensemble\n\n"
       "The ensemble weight is picked on **val** only (grid 0, 0.1, …, 1), then applied once to test."),
    code('''ENS = None
pv = glob.glob("/kaggle/input/**/preds_val_test.npz", recursive=True)
if pv and LIMIT is None:
    old = np.load(pv[0])
    for k in ["finetune (full)", "rad_dino+mlp (full+crop)"]:
        P[k] = (old[f"{k}|val"], old[f"{k}|test"])
        assert P[k][0].shape == (len(va), 14) and P[k][1].shape == (len(te), 14), f"{k}: split size mismatch"
        print(f"{k:42s} test mAUROC {api.evaluate(Y[te], P[k][1])['mean_auroc']:.4f}  (from 06)")
    a, b = P["rad_dino+attn (full)"], P["finetune (full)"]
    ws = np.round(np.linspace(0, 1, 11), 1)
    vals = [api.evaluate(Y[va], w * a[0] + (1 - w) * b[0])["mean_auroc"] for w in ws]
    w = ws[int(np.argmax(vals))]
    ENS = f"ensemble attn+finetune (w={w})"
    report(ENS, "ensemble", w * a[0] + (1 - w) * b[0], w * a[1] + (1 - w) * b[1], max(vals), 0)
else:
    print("no preds_val_test.npz from 06 (or LIMIT set) — skipping the fine-tuning comparison")'''),
    md("## 5. Paired bootstrap (A − B, same resampled test images)"),
    code('''PAIRS = [
    ("rad_dino+attn (full)", "rad_dino+mlp cls (full)", "attention head vs CLS-only MLP"),
    ("rad_dino+mlp cls+meanpatch (full)", "rad_dino+mlp cls (full)", "mean patch tokens vs CLS only"),
    ("rad_dino+attn (full)", "rad_dino+mlp cls+meanpatch (full)", "attention vs mean pooling"),
    ("rad_dino+attn (full)", "rad_dino+mlp (full+crop)", "attention head vs previous best head"),
    ("finetune (full)", "rad_dino+attn (full)", "fine-tune vs attention head"),
    (ENS, "finetune (full)", "ensemble vs fine-tune"),
]
sig = []
for a, b, q in PAIRS:
    if a in P and b in P:
        r = api.paired_bootstrap(Y[te], P[a][1], P[b][1], n_boot=1000)
        sig.append({"question": q, "A": a, "B": b, **r})
        print(f"{q:40s} diff {r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] p={r['p_value']:.3f}")
sig = pd.DataFrame(sig); sig.to_csv(f"{OUT}/paired_bootstrap_attn.csv", index=False)
np.savez_compressed(f"{OUT}/preds_attn.npz", **{f"{k}|{s}": v[i] for k, v in P.items() for i, s in enumerate(["val", "test"])})
sig.round(4)'''),
    md("## 6. Per-label AUROC"),
    code('''cols = [k for k in ["rad_dino+mlp cls (full)", "rad_dino+attn (full)", "finetune (full)", ENS] if k in P]
per = pd.DataFrame({k: api.per_label_auroc(Y[te], P[k][1]) for k in cols}, index=api.LABELS)
per["attn − cls"] = per["rad_dino+attn (full)"] - per["rad_dino+mlp cls (full)"]
per.to_csv(f"{OUT}/per_label_auroc_attn.csv"); per.round(3)'''),
    md("## 7. Where does each label's query look?\n\n"
       "For four findings: the positive test image the attention head is most confident about, with that label's "
       "attention over the 8x8 patch grid (averaged over heads). Attention shows where the head pooled features "
       "from — it is not a segmentation of the lesion."),
    code('''import matplotlib.pyplot as plt
p_te = P["rad_dino+attn (full)"][1]
show = ["Cardiomegaly", "Effusion", "Pneumothorax", "Mass"]
fig, axs = plt.subplots(2, len(show), figsize=(4 * len(show), 8))
for col, lab in enumerate(show):
    j = api.LABELS.index(lab)
    pos = np.flatnonzero(Y[te][:, j] == 1)
    i = pos[np.argmax(p_te[pos, j])]
    _, w = attn.predict(T["test"][i:i + 1], return_attn=True)
    img = api.read_xray(nih.df.path.iloc[te[i]])
    ext = (0, img.shape[1], img.shape[0], 0)
    axs[0, col].imshow(img, cmap="gray"); axs[0, col].set_title(f"{lab}  p={p_te[i, j]:.2f}")
    axs[1, col].imshow(img, cmap="gray")
    axs[1, col].imshow(w[0, j].reshape(GRID, GRID), cmap="jet", alpha=0.4, extent=ext, interpolation="bilinear")
    axs[1, col].set_title(f"{lab} query attention")
    for ax in axs[:, col]:
        ax.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/attn_maps.png", dpi=100)'''),
])

# ---- shared snippets for 12/14: NIH tokens, seeds, VinDr scoring -------------------------
NIH_SPLITS = '''Y = nih.df[api.LABELS].to_numpy(np.float32)
tr, va, te = nih.index("train"), nih.index("val"), nih.index("test")

def load_nih_tokens(filename):
    Tm, rows, _ = api.load_token_cache(filename, nih.df.image)  # matched by image name via index.csv
    T = {s: np.asarray(Tm[rows[ix]]) for s, ix in [("train", tr), ("val", va), ("test", te)]}
    print(filename, Tm.shape, f"{sum(v.nbytes for v in T.values()) / 1e9:.1f} GB in RAM")
    return T'''

SCORE = '''SEEDS = [0, 1, 2]
Yte9 = api.nih_to_vindr_scores(Y[te])  # NIH test mapped to the 9 VinDr classes
PRED, ROWS = {}, []  # PRED: name -> {"val": NIH val, "test": NIH test, "vindr": VinDr} probabilities

def score(name, seed=-1, val_auc=np.nan, secs=0.0, group=None, **extra):
    p = PRED[name]
    r = {"method": name, "group": group or name, "seed": seed, "val_mean_auroc": val_auc,
         "train_seconds": round(secs, 1),
         "nih_test_14": api.evaluate(Y[te], p["test"])["mean_auroc"],
         "nih_test_9": api.evaluate_labels(Yte9, api.nih_to_vindr_scores(p["test"]), api.VINDR_LABELS, n_boot=0)["mean_auroc"],
         "vindr_9": api.evaluate_labels(Yv, api.nih_to_vindr_scores(p["vindr"]), api.VINDR_LABELS, n_boot=0)["mean_auroc"],
         **extra}
    ROWS.append(r)
    print(f"{name:46s} NIH-14 {r['nih_test_14']:.4f}  NIH-9 {r['nih_test_9']:.4f}  VinDr-9 {r['vindr_9']:.4f}")

def val_weighted(a, b):
    """w * a + (1 - w) * b, w picked on NIH val only (grid 0, 0.1, ..., 1), then applied to test and VinDr."""
    ws = np.round(np.linspace(0, 1, 11), 1)
    vals = [api.evaluate(Y[va], w * a["val"] + (1 - w) * b["val"])["mean_auroc"] for w in ws]
    w = float(ws[int(np.argmax(vals))])
    return {k: w * a[k] + (1 - w) * b[k] for k in ("val", "test", "vindr")}, w, max(vals)

def attn_seeds(T, Tv, backbone):
    heads = {}
    for s in SEEDS:
        t0 = time.time()
        head = api.train_attn_head(T["train"], Y[tr], T["val"], Y[va], device=DEVICE, seed=s, verbose=False)
        secs = time.time() - t0
        name = f"{backbone}+attn s{s}"
        PRED[name] = {"val": head.predict(T["val"]), "test": head.predict(T["test"]), "vindr": head.predict(Tv)}
        score(name, s, head.best_val, secs, group=f"{backbone}+attn")
        torch.save({"state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, "config": head.config,
                    "encoder": backbone, "seed": s, "labels": api.LABELS}, f"{OUT}/attn_head_{backbone}_s{s}.pt")
        heads[s] = head
    return heads

def summarise(path):
    res = pd.DataFrame(ROWS); res.to_csv(path, index=False)
    g = res.groupby("group", sort=False)[["nih_test_14", "nih_test_9", "vindr_9"]]
    out = g.mean().round(4).astype(str) + " ± " + g.std().fillna(0).round(4).astype(str)
    out["n_seeds"] = g.size()
    return out

def paired_table(pairs, path, datasets=("NIH test (14)", "VinDr (9)")):
    get = {"NIH test (14)": (Y[te], lambda p: p["test"]),
           "VinDr (9)": (Yv, lambda p: api.nih_to_vindr_scores(p["vindr"]))}
    rows = []
    for a, b, q in pairs:
        for ds in datasets:
            y, f = get[ds]
            r = api.paired_bootstrap(y, f(PRED[a]), f(PRED[b]), n_boot=1000)
            rows.append({"question": q, "dataset": ds, "A": a, "B": b, **r})
            print(f"{q:42s} {ds:14s} diff {r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] p={r['p_value']:.3f}")
    out = pd.DataFrame(rows); out.to_csv(path, index=False)
    return out.round(4)

def per_label_vindr(names, path):
    per = pd.DataFrame({k: api.per_label_auroc(Yv, api.nih_to_vindr_scores(PRED[k]["vindr"])) for k in names},
                       index=api.VINDR_LABELS)
    per.loc["mean"] = per.mean(); per.to_csv(path)
    return per.round(3)

def save_preds(path):
    np.savez_compressed(path, vindr_image=np.asarray(VIN_IMAGES).astype(str),
                        **{f"{k}|{s}": v for k, d in PRED.items() for s, v in d.items()})'''

# ---- 12: RAD-DINO attention head, 3 seeds + VinDr ------------------------------------------
write("12_rad_dino_seeds_vindr.ipynb", header(
    "12 — RAD-DINO attention head: 3 seeds + external validation on VinDr-CXR",
    "11 trained the attention head once (seed 0, NIH test 0.826). Two open questions: is that stable across "
    "random seeds, and does the gain over fine-tuning survive on another hospital? Here the head is re-trained "
    "with seeds 0, 1, 2 (seed 0 should reproduce 11) and every model is applied **unchanged** to VinDr-CXR "
    "(2 Hanoi hospitals, radiologist labels, the 9 classes shared with NIH — same protocol as 07). The "
    "attn+fine-tune ensemble weight is chosen on NIH val only.\n\n"
    "**Inputs**: NIH dataset; output of 10 (`rad_dino_tokens8_full.npy`); output of 11 (`preds_attn.npz`, for the "
    "fine-tuned DenseNet's NIH val/test predictions); output of 04a (`densenet121_full.pth`); VinDr exactly as in "
    "07 (competition `train.csv` + a PNG version of the train images). GPU T4, Internet ON, ~1–1.5 h. "
    "Outputs used by 14: `preds_rad_dino_seeds.npz`, `vindr_index.csv`.") + [
    md("## 0b. Check every input before spending GPU time"),
    code('''def need(*patterns, what):
    for pat in patterns:
        hits = sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
        if hits:
            print(f"ok  {pat}: {hits[0]}")
            return hits[0]
    raise FileNotFoundError(f"missing input {' or '.join(patterns)} -> Add Input: {what}")

TOKENS = need("rad_dino_tokens8_full.npy", what="the output of notebook 10")
PREDS = need("preds_attn.npz", "preds_val_test.npz", what="the output of notebook 11 (or 06)")
CKPT = need("densenet121_full.pth", what="the output of notebook 04a (fine-tuned DenseNet, full image)")
need("train.csv", what="the VinDr train.csv dataset (as in 07)")'''),
    md("## 1. VinDr-CXR: labels, RAD-DINO tokens, fine-tuned DenseNet predictions"),
    code('''vin = api.load_vindr(["/kaggle/input"], min_readers=2, limit=LIMIT)
Yv = vin[api.VINDR_LABELS].to_numpy(np.float32)
VIN_IMAGES = vin.image.values
vin[["image"] + api.VINDR_LABELS].to_csv(f"{OUT}/vindr_index.csv", index=False)  # row order + labels
emb = api.get_embedder("rad_dino", DEVICE)
t0 = time.time()
api.extract_tokens(vin, emb, f"{OUT}/vindr_rad_dino_tokens8.npy", grid=8, batch_size=32, num_workers=4)
Tv = np.load(f"{OUT}/vindr_rad_dino_tokens8.npy")
del emb; torch.cuda.empty_cache()
print(Tv.shape, f"{(time.time() - t0) / 60:.1f} min")'''),
    code('''model = api.build_densenet(CKPT, DEVICE)
p_ft_vin = api.predict_densenet(model, vin.path, None, device=DEVICE)
del model; torch.cuda.empty_cache()'''),
    md("## 2. NIH tokens + fine-tuning predictions"),
    code(NIH_SPLITS),
    code('''T = load_nih_tokens("rad_dino_tokens8_full.npy")
old = np.load(PREDS)
FT = {"val": old["finetune (full)|val"], "test": old["finetune (full)|test"], "vindr": p_ft_vin}
assert FT["val"].shape == (len(va), 14) and FT["test"].shape == (len(te), 14), \\
    "the fine-tune predictions cover the full NIH split — run with LIMIT = None"'''),
    md("## 3. Three seeds (+ val-weighted ensemble with fine-tuning)"),
    code(SCORE),
    code('''PRED["finetune (full)"] = FT
score("finetune (full)")
heads = attn_seeds(T, Tv, "rad_dino")
for s in SEEDS:
    name = f"ensemble rad_dino+attn+finetune s{s}"
    PRED[name], w, v = val_weighted(PRED[f"rad_dino+attn s{s}"], FT)
    score(name, s, v, group="ensemble rad_dino+attn+finetune", w=w)
print("11 reported rad_dino+attn = 0.8260 on NIH test — seed 0 above should match it closely.")'''),
    md("## 4. Mean ± std over seeds\n\n"
       "`nih_test_14` = 14 NIH labels; `nih_test_9` and `vindr_9` = the 9 shared classes (Mass/Nodule merged by max), "
       "so the NIH → VinDr drop is read across those two columns."),
    code('''summary = summarise(f"{OUT}/results_seeds_rad_dino.csv")
summary'''),
    md("## 5. Paired bootstrap on VinDr (seed 0; the NIH-test pairs are in 11)"),
    code('''paired_table([("rad_dino+attn s0", "finetune (full)", "attention head vs fine-tune"),
              ("ensemble rad_dino+attn+finetune s0", "finetune (full)", "ensemble vs fine-tune")],
             f"{OUT}/paired_bootstrap_vindr_rad_dino.csv", datasets=("VinDr (9)",))'''),
    md("## 6. Per-label AUROC on VinDr"),
    code('''per_label_vindr(["finetune (full)", "rad_dino+attn s0", "ensemble rad_dino+attn+finetune s0"],
                f"{OUT}/per_label_vindr_rad_dino.csv")'''),
    code('''save_preds(f"{OUT}/preds_rad_dino_seeds.npz")
sorted(os.listdir(OUT))'''),
])

# ---- 13: CheXFound tokens (NIH + VinDr) ---------------------------------------------------
CHEX_TOKENS = "chexfound_tokens8_full.npy"
write("13_embed_chexfound_tokens.ipynb", header(
    "13 — Embedding API: CheXFound patch tokens (NIH + VinDr)",
    "CheXFound (Yang et al., the paper this project started from) is a DINOv2 **ViT-L/16** with 4 register "
    "tokens, pretrained self-supervised on CXR-987K at 512 px. Its weights are on Hugging Face "
    "(`DIAL-RPI/CheXFound`); the network is built with Meta's DINOv2 code from torch.hub and the weights are "
    "loaded with `strict=True`, so any architecture mismatch fails here, not silently. Tokens are stored exactly "
    "like 10 (CLS + 8x8 pooled patches, float16): NIH ~15 GB, VinDr ~2 GB.\n\n"
    "Note for the paper: CXR-987K includes all 112,120 NIH images (no labels — not label leakage, but the "
    "encoder has seen the NIH test images; RAD-DINO's pretraining also included NIH images).\n\n"
    "**Inputs**: NIH dataset + VinDr as in 07 (competition `train.csv` + PNG train images). "
    "**Accelerator: GPU T4 x2** (both GPUs are used), Internet ON. VinDr runs first (~20–40 min) so a problem "
    "shows up early; NIH then takes several hours — the log prints img/s.") + [
    md("## 1. Load + sanity check (PCA of the 32x32 patch tokens should outline the anatomy)"),
    code('''emb = api.get_embedder("chexfound", DEVICE)
print(torch.cuda.device_count(), "GPU(s):", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'''),
    code('''import matplotlib.pyplot as plt
paths = nih.df.path.iloc[nih.index("test")[:4]].tolist()
x = torch.stack([emb.transform(api.read_xray(p)) for p in paths])
tok = emb.tokens(x, 32).cpu().numpy()[:, 1:]
assert np.isfinite(tok).all(), "non-finite tokens"
flat = tok.reshape(-1, tok.shape[-1]); flat = flat - flat.mean(0)
pcs = flat @ np.linalg.svd(flat, full_matrices=False)[2][:3].T
pcs = (pcs - pcs.min(0)) / (pcs.max(0) - pcs.min(0))
fig, axs = plt.subplots(2, 4, figsize=(16, 8))
for i, p in enumerate(paths):
    axs[0, i].imshow(api.read_xray(p), cmap="gray")
    axs[1, i].imshow(pcs[i * 1024:(i + 1) * 1024].reshape(32, 32, 3))
    for a in axs[:, i]:
        a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/chexfound_pca_check.png", dpi=60)'''),
    md("## 2. VinDr-CXR tokens"),
    code('''vin = api.load_vindr(["/kaggle/input"], min_readers=2, limit=LIMIT)
vin[["image"] + api.VINDR_LABELS].to_csv(f"{OUT}/vindr_index.csv", index=False)  # row order + labels
t0 = time.time()
api.extract_tokens(vin, emb, f"{OUT}/vindr_chexfound_tokens8.npy", grid=8, batch_size=64, num_workers=4)
print(f"{(time.time() - t0) / 60:.1f} min")'''),
    md("## 3. NIH tokens"),
    code(f'''t0 = time.time()
path = api.extract_tokens(nih.df, emb, f"{{OUT}}/{CHEX_TOKENS}", grid=8, batch_size=64, num_workers=4)
nih.df[["image", "split"]].to_csv(f"{{OUT}}/index.csv", index=False)  # row order, checked in 14
print(path, np.load(path, mmap_mode="r").shape, f"{{(time.time() - t0) / 3600:.2f}} h")'''),
])

# ---- 14: CheXFound vs RAD-DINO, same head -------------------------------------------------
write("14_chexfound_vs_rad_dino.ipynb", header(
    "14 — CheXFound vs RAD-DINO: same attention head, same split, same external test",
    "Trains exactly the 11/12 heads on CheXFound tokens (MLP on CLS, MLP on [CLS, mean patch], attention head x 3 "
    "seeds) and compares with RAD-DINO's attention head from 12 and the fine-tuned DenseNet, on NIH test and on "
    "VinDr-CXR. Ensembles (CheXFound + fine-tune, CheXFound + RAD-DINO) use a weight chosen on NIH val only.\n\n"
    "**Inputs**: NIH dataset; output of 13 (CheXFound tokens + `vindr_index.csv`); output of 12 "
    "(`preds_rad_dino_seeds.npz`). VinDr images are not needed (labels come from `vindr_index.csv`). "
    "~20 GB RAM; GPU T4, ~45–60 min (mostly bootstrap).") + [
    md("## 1. Load CheXFound tokens + the RAD-DINO / fine-tune predictions from 12"),
    code(NIH_SPLITS),
    code(f'''T = load_nih_tokens("{CHEX_TOKENS}")
Tvm, _, vidx = api.load_token_cache("vindr_chexfound_tokens8.npy", index_name="vindr_index.csv")
Tv = np.asarray(Tvm)
Yv = vidx[api.VINDR_LABELS].to_numpy(np.float32)
VIN_IMAGES = vidx.image.astype(str).values
GRID = int(round((T["test"].shape[1] - 1) ** 0.5))

rd = np.load(glob.glob("/kaggle/input/**/preds_rad_dino_seeds.npz", recursive=True)[0])
vpos = pd.Index(rd["vindr_image"]).get_indexer(VIN_IMAGES)  # align 12's VinDr rows to 13's by image id
assert (vpos >= 0).all(), "VinDr image sets of 12 and 13 differ"

def from12(name):
    return {{"val": rd[f"{{name}}|val"], "test": rd[f"{{name}}|test"], "vindr": rd[f"{{name}}|vindr"][vpos]}}

assert rd["finetune (full)|test"].shape == (len(te), 14), "12 ran on the full NIH split — run with LIMIT = None"
print(Tv.shape, "VinDr;", GRID, "x", GRID, "patch grid")'''),
    code(SCORE),
    md("## 2. References (from 12) + CheXFound MLP baselines"),
    code('''PRED["finetune (full)"] = from12("finetune (full)")
score("finetune (full)")
for s in SEEDS:
    PRED[f"rad_dino+attn s{s}"] = from12(f"rad_dino+attn s{s}")
    score(f"rad_dino+attn s{s}", s, group="rad_dino+attn")

def meanpatch(t, chunk=4096):  # in chunks: a float32 copy of all CheXFound patch tokens would not fit in RAM
    return np.concatenate([t[i:i + chunk, 1:].mean(1, dtype=np.float32) for i in range(0, len(t), chunk)])

feats = {
    "cls": lambda t: t[:, 0].astype(np.float32),
    "cls+meanpatch": lambda t: np.concatenate([t[:, 0].astype(np.float32), meanpatch(t)], 1),
}
for fname, f in feats.items():
    X, Xv = {k: f(v) for k, v in T.items()}, f(Tv)
    t0 = time.time()
    head = api.train_head(X["train"], Y[tr], X["val"], Y[va], kind="mlp", device=DEVICE, verbose=False)
    name = f"chexfound+mlp {fname}"
    PRED[name] = {"val": head.predict(X["val"]), "test": head.predict(X["test"]), "vindr": head.predict(Xv)}
    score(name, 0, head.best_val, time.time() - t0)
del X, Xv'''),
    md("## 3. CheXFound attention head x 3 seeds + val-weighted ensembles"),
    code('''heads = attn_seeds(T, Tv, "chexfound")
for s in SEEDS:
    for other, tag in [("finetune (full)", "finetune"), (f"rad_dino+attn s{s}", "rad_dino+attn")]:
        name = f"ensemble chexfound+attn+{tag} s{s}"
        PRED[name], w, v = val_weighted(PRED[f"chexfound+attn s{s}"], PRED[other])
        score(name, s, v, group=f"ensemble chexfound+attn+{tag}", w=w)'''),
    md("## 4. Mean ± std over seeds"),
    code('''summary = summarise(f"{OUT}/results_chexfound.csv")
summary'''),
    md("## 5. Paired bootstrap (seed 0, NIH test and VinDr)"),
    code('''paired_table([
    ("chexfound+attn s0", "rad_dino+attn s0", "CheXFound vs RAD-DINO (same head)"),
    ("chexfound+attn s0", "finetune (full)", "CheXFound attn vs fine-tune"),
    ("chexfound+attn s0", "chexfound+mlp cls", "attention vs CLS-only MLP (CheXFound)"),
    ("ensemble chexfound+attn+rad_dino+attn s0", "chexfound+attn s0", "two-encoder ensemble vs CheXFound"),
], f"{OUT}/paired_bootstrap_chexfound.csv")'''),
    md("## 6. Per-label AUROC"),
    code('''names = ["finetune (full)", "rad_dino+attn s0", "chexfound+attn s0"]
per = pd.DataFrame({k: api.per_label_auroc(Y[te], PRED[k]["test"]) for k in names}, index=api.LABELS)
per["chexfound − rad_dino"] = per["chexfound+attn s0"] - per["rad_dino+attn s0"]
per.loc["mean"] = per.mean()
per.to_csv(f"{OUT}/per_label_auroc_chexfound.csv"); per.round(3)'''),
    code('''per_label_vindr(names, f"{OUT}/per_label_vindr_chexfound.csv")'''),
    md("## 7. Where does each label's query look? (CheXFound, seed 0)"),
    code('''import matplotlib.pyplot as plt
attn, p_te = heads[0], PRED["chexfound+attn s0"]["test"]
show = ["Cardiomegaly", "Effusion", "Pneumothorax", "Mass"]
fig, axs = plt.subplots(2, len(show), figsize=(4 * len(show), 8))
for col, lab in enumerate(show):
    j = api.LABELS.index(lab)
    pos = np.flatnonzero(Y[te][:, j] == 1)
    i = pos[np.argmax(p_te[pos, j])]
    _, w = attn.predict(T["test"][i:i + 1], return_attn=True)
    img = api.read_xray(nih.df.path.iloc[te[i]])
    ext = (0, img.shape[1], img.shape[0], 0)
    axs[0, col].imshow(img, cmap="gray"); axs[0, col].set_title(f"{lab}  p={p_te[i, j]:.2f}")
    axs[1, col].imshow(img, cmap="gray")
    axs[1, col].imshow(w[0, j].reshape(GRID, GRID), cmap="jet", alpha=0.4, extent=ext, interpolation="bilinear")
    axs[1, col].set_title(f"{lab} query attention")
    for ax in axs[:, col]:
        ax.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/attn_maps_chexfound.png", dpi=100)'''),
    code('''save_preds(f"{OUT}/preds_chexfound.npz")
sorted(os.listdir(OUT))'''),
])
