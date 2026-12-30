"""
Runs the demo model on a whole folder of labelled images and reports how it does — e.g. on the VinDr-CXR
sample set exported by notebook 09 (radiologist labels, 9 classes shared with NIH).

    python demo/evaluate_folder.py                      # demo/vindr_samples
    python demo/evaluate_folder.py --folder demo/demo_samples

With ~50 images per-class AUROC is very noisy: read it as a sanity check, not as a result. The paper's
VinDr number (0.878 on 15,000 images) is the one to quote.
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

from predictor import Predictor, api

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--folder", default=os.path.join(HERE, "vindr_samples"))
ap.add_argument("--head", default=os.path.join(HERE, "demo_head.pt"))
ap.add_argument("--out", default=None, help="CSV with per-image predictions (default: <folder>/predictions.csv)")
args = ap.parse_args()

df = pd.read_csv(os.path.join(args.folder, "samples.csv"))
vindr = "labels" in df.columns and all(l in df.columns for l in api.VINDR_LABELS)
P = Predictor(args.head)

probs, rows = [], []
for k, r in enumerate(df.itertuples()):
    out = P.predict(np.asarray(Image.open(os.path.join(args.folder, r.image)).convert("L")))
    probs.append(out["probs"])
    top = [P.labels[j] for j in np.argsort(-out["probs"])[:3]]
    rows.append({"image": r.image, "truth": getattr(r, "labels", getattr(r, "nih_labels", "")),
                 "top3": ", ".join(top), "box_ok": out["box_ok"], "ms": round(out["ms"]["total"])})
    print(f"\r{k + 1}/{len(df)}", end="")
print()
probs = np.stack(probs)

if vindr:   # map 14 NIH outputs onto the 9 VinDr classes, as in notebook 07
    labels = api.VINDR_LABELS
    y = df[labels].to_numpy(np.float32)
    p = api.nih_to_vindr_scores(probs)
    thr_full = P.thresholds   # a VinDr class is flagged if any of its NIH outputs is above its own threshold
    above = np.stack([np.stack([probs[:, P.labels.index(n)] >= thr_full[P.labels.index(n)]
                                for n in api.VINDR_TO_NIH[v]], 1).any(1) for v in labels], 1)
else:       # NIH-style samples.csv: rebuild the 14 binary labels from the pipe-separated string
    labels = P.labels
    y = np.array([[float(l in str(s).split("|")) for l in labels] for s in df.nih_labels], np.float32)
    p, above = probs, probs >= P.thresholds

rep = []
for j, lab in enumerate(labels):
    npos = int(y[:, j].sum())
    tp = int((above[:, j] & (y[:, j] == 1)).sum())
    fp = int((above[:, j] & (y[:, j] == 0)).sum())
    auc = api.per_label_auroc(y[:, [j]], p[:, [j]])[0]
    rep.append({"class": lab, "positives": npos, "AUROC": round(float(auc), 3) if not np.isnan(auc) else None,
                "caught": f"{tp}/{npos}", "false alarms": fp})
rep = pd.DataFrame(rep)
m = api.evaluate_labels(y, p, labels, n_boot=1000)
print(rep.to_string(index=False))
print(f"\nmean AUROC over classes with positives: {m['mean_auroc']:.3f}  "
      f"(95% bootstrap CI {m['ci_low']:.3f}–{m['ci_high']:.3f}, n = {len(df)} images)")
none = y.sum(1) == 0
print(f"images with no finding: {int(none.sum())}, of which flagged with >= 1 finding: "
      f"{int((above[none].any(1)).sum())}")
print(f"lung box fallback: {int((~pd.Series([r['box_ok'] for r in rows])).sum())}  ·  "
      f"mean time {np.mean([r['ms'] for r in rows]):.0f} ms/image on {P.device}")
out_csv = args.out or os.path.join(args.folder, "predictions.csv")
pd.concat([pd.DataFrame(rows), pd.DataFrame(probs, columns=P.labels).round(3)], axis=1).to_csv(out_csv, index=False)
print("per-image predictions:", out_csv)
