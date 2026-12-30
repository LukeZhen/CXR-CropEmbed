"""
Crop-then-Embed live demo (Gradio, runs fully offline once the RAD-DINO weights are cached).

    python demo/app.py                         # final model: frozen RAD-DINO + label-query attention head
    python demo/app.py --head demo/demo_head.pt  # first version: lung crop + CLS embeddings + MLP head
    python demo/app.py --dev                   # UI test with an untrained head
Then open http://127.0.0.1:7860
"""
import argparse
import glob
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from predictor import Predictor, attention_overlay, query_overlay  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, DARK, GRID, INK2, MUTED = "#2a78d6", "#eb6834", "#2b2f36", "#e4e3df", "#52514e", "#b8c0bd"
AUTO = "auto (most likely finding)"

ap = argparse.ArgumentParser()
ap.add_argument("--head", default=os.path.join(HERE, "lqa_head.pt"))
ap.add_argument("--samples", nargs="*", default=[os.path.join(HERE, "demo_samples"),
                                                 os.path.join(HERE, "vindr_samples")],
                help="folders of example images, each optionally with a samples.csv of labels")
ap.add_argument("--dev", action="store_true", help="run with an untrained head (UI testing only)")
ap.add_argument("--port", type=int, default=7860)
args, _ = ap.parse_known_args()

if not args.dev and not os.path.exists(args.head):
    raise SystemExit(f"\nMissing {args.head}\n"
                     "lqa_head.pt is the trained head of notebook 11 (results/attn/attn_head.pt with its test "
                     "AUROCs). Put it in CXR-CropEmbed/demo/, or start with --dev to try the interface.\n")
P = Predictor(None if args.dev else args.head)
NAMES = [l.replace("_", " ") for l in P.labels]
LQA = P.kind == "lqa"

# example sets: NIH test images (notebook 08) and VinDr-CXR images (notebook 09), each with its labels
samples = {}     # file name -> (label source, labels)
sample_sets = []  # (gallery title, [paths])
for folder in args.samples:
    paths = sorted(p for ext in ("png", "jpg", "jpeg") for p in glob.glob(os.path.join(folder, f"*.{ext}")))
    if not paths:
        continue
    csv = os.path.join(folder, "samples.csv")
    title = os.path.basename(folder.rstrip("/\\"))
    if os.path.exists(csv):
        df = pd.read_csv(csv)
        col = "labels" if "labels" in df.columns else "nih_labels"
        source = df["source"].iloc[0] if "source" in df.columns else "NIH (report-mined)"
        for _, r in df.iterrows():
            samples[r.image] = (source, r[col].replace("_", " ").replace("|", ", "))
        title = ("VinDr-CXR, Vietnam — never seen in training" if "VinDr" in source
                 else "NIH test images (random, not cherry-picked)")
    sample_sets.append((title, paths))


def prob_chart(probs, thr=None, top=()):
    order = np.argsort(probs)
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=110)
    for k, j in enumerate(order):
        hit = (probs[j] >= thr[j]) if thr is not None else (j in top)
        ax.barh(k, probs[j], height=0.62, color=(ORANGE if thr is None else "#12b886") if hit else MUTED)
        if thr is not None:
            ax.plot([thr[j], thr[j]], [k - 0.38, k + 0.38], color=DARK, lw=1.4)
        ax.text(max(probs[j], thr[j] if thr is not None else 0) + 0.02, k, f"{probs[j]:.2f}", va="center",
                fontsize=8.5, color=INK2)
    ax.set_yticks(np.arange(len(order)), [NAMES[j] for j in order], fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Predicted probability   (| = decision threshold chosen on validation)" if thr is not None
                  else "Predicted probability   (orange = 3 most likely findings)", fontsize=8.5, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def maps_grid(img, maps, probs, truth=()):
    fig, axes = plt.subplots(2, 7, figsize=(10.5, 3.6), dpi=100)
    for k, ax in enumerate(axes.flat):
        ax.imshow(query_overlay(img, maps[k]))
        ax.set_xticks([]), ax.set_yticks([])
        hit = NAMES[k] in truth
        for sp in ax.spines.values():
            sp.set_color(ORANGE if hit else GRID)
            sp.set_linewidth(2.4 if hit else 0.6)
        ax.set_title(f"{NAMES[k]}\np={probs[k]:.2f}", fontsize=7.5, color=ORANGE if hit else DARK)
    fig.tight_layout()
    return fig


def truth_of(path):
    name = os.path.basename(path)
    return samples.get(name, (None, None))


def run(path, finding=AUTO):
    if not path:
        return None, None, None, "Upload a frontal chest X-ray or pick an example."
    img = np.asarray(Image.open(path).convert("L"))
    out = P.predict(img)
    probs = out["probs"]
    source, labels = truth_of(path)
    truth = set(labels.split(", ")) if labels else set()
    lines = ["**DEV MODE — untrained head, probabilities are meaningless.**"] if P.dev_mode else []

    if LQA:
        top = [int(j) for j in np.argsort(-probs)[:3]]
        k = top[0] if finding in (None, AUTO) else NAMES.index(finding)
        view = query_overlay(img, out["maps"][k])
        lines.append("**Most likely findings:** " + ", ".join(f"{NAMES[j]} ({probs[j]:.2f})" for j in top))
        lines.append(f"**Attention shown for:** {NAMES[k]} — where this finding's query looked "
                     "(8×8 grid; not a lesion outline)")
        chart, grid = prob_chart(probs, top=top), maps_grid(img, out["maps"], probs, truth)
    else:
        view = attention_overlay(out["crop"], out["attention"])
        boxed = Image.fromarray(img).convert("RGB")
        x0, y0, x1, y1 = out["box"]
        ImageDraw.Draw(boxed).rectangle([x0, y0, x1, y1], outline=(18, 184, 134) if out["box_ok"] else (220, 60, 60),
                                        width=max(3, img.shape[1] // 200))
        found = [NAMES[j] for j in np.argsort(-probs) if out["above"][j]]
        lines.append("**Findings above threshold:** " + (", ".join(found) if found else "none"))
        chart, grid = prob_chart(probs, thr=P.thresholds), None
        view = np.asarray(boxed) if finding == "box" else view

    if labels:
        lines.append(f"**Ground truth — {source}:** {labels}")
        if "VinDr" in source:
            lines.append("VinDr has 9 classes in common with NIH; Nodule/Mass = max(Mass, Nodule). "
                         "Other NIH outputs have no VinDr label to compare with.")
    ms = out["ms"]
    lines.append(f"**Time:** {ms['total']:.0f} ms on {P.device.upper()}")
    if not P.dev_mode:
        model = ("frozen RAD-DINO + label-query attention head" if LQA
                 else "lung crop + frozen RAD-DINO CLS + MLP head (first version)")
        lines.append(f"**Model:** {model}, {P.n_params:,} trained parameters · NIH official test mean AUROC "
                     f"{P.test_mean_auroc:.3f}")
    return view, grid, chart, "\n\n".join(lines)


TITLE = ("## Crop-then-Embed — chest X-ray classification with a frozen RAD-DINO encoder\n"
         + ("Frozen RAD-DINO → CLS + 8×8 patch tokens → **label-query attention head**: each of the 14 findings "
            "has its own query that looks for evidence in the image. " if LQA else
            "Lung crop (PSPNet) → frozen RAD-DINO embeddings of the full image and the crop → MLP head. ")
         + "**Research prototype — not for clinical use.**")

with gr.Blocks(title="Crop-then-Embed demo") as demo:
    gr.Markdown(TITLE)
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Chest X-ray (frontal)", type="filepath", height=360)
            pick = gr.Dropdown([AUTO] + NAMES, value=AUTO, label="Attention map for finding") if LQA else \
                gr.State(None)
            btn = gr.Button("Analyse", variant="primary")
            for title, paths in sample_sets:
                gr.Examples(paths, inputs=inp, label=title, examples_per_page=10)
        with gr.Column(scale=1):
            view = gr.Image(label="Query attention of the selected finding" if LQA
                            else "Where RAD-DINO's CLS token attends in the lung crop (not a diagnosis)", height=320)
            info = gr.Markdown()
        with gr.Column(scale=1):
            chart = gr.Plot(label="14 findings")
    grid = gr.Plot(label="All 14 label queries (orange frame = finding in the image's label)", visible=LQA)

    btn.click(run, inputs=[inp, pick], outputs=[view, grid, chart, info])
    if LQA:
        pick.change(run, inputs=[inp, pick], outputs=[view, grid, chart, info])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=args.port, show_error=True)
