"""
arXiv-preprint style version of the paper (single column, Times, booktabs tables, "A Preprint" header).

    python report/make_figures_arxiv.py    (xray_env, once: new figures in figures/arxiv/)
    python report/build_paper_arxiv.py     -> report/CropEmbed_arxiv.docx  (export to PDF with Word)

Rules kept from the advisor's feedback: no training time, no storage sizes, no money; our rows in bold.
"""
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_common import tex2omml
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "CropEmbed_arxiv.docx")
XSL = etree.XSLT(etree.parse(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"))

TITLE = ("Crop-then-Embed: Frozen Foundation-Model Tokens and a Label-Query Attention Head for Multi-Label "
         "Chest X-ray Classification")
AUTHORS = [(n, __import__("paper_common").EMAILS.get(n, "")) for n in ("Duong Bao Loc", "Hoang Vy Khang")]
AFFIL = ["International Bachelor's Program for Informatics", "Yuan Ze University, Taoyuan, Taiwan"]
DATE = "November 22, 2026"
TEXT_W = 6.5
FONT = "Times New Roman"

import sys  # noqa: E402
sys.path.insert(0, HERE)
from paper_common import ADVISOR, REFS  # noqa: E402

REF_N = {k: i + 1 for i, (k, _) in enumerate(REFS)}


def c(*keys):
    return "[" + ", ".join(str(REF_N[k]) for k in keys) + "]"


FIGS = ["overview", "head", "data", "protocol", "nih_label", "results", "vindr_label", "seeds", "agreement",
        "crop", "attn14", "attn_top", "shortcut"]
TABS = ["related", "params", "data", "mapping", "settings", "main", "published", "vindr", "head", "crop",
        "encoder"]
FN = {k: i + 1 for i, k in enumerate(FIGS)}
TN = {k: i + 1 for i, k in enumerate(TABS)}
EQ = {}


def F(k):
    return f"Figure {FN[k]}"


def T(k):
    return f"Table {TN[k]}"


# ---- document and page setup -------------------------------------------------------------------
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = FONT, Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.space_before = Pt(0)
st.paragraph_format.line_spacing = 1.1

sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(1)
sec.top_margin, sec.bottom_margin = Inches(1), Inches(1)
sec.header_distance = sec.footer_distance = Inches(0.5)
sec.different_first_page_header_footer = True


def _field(run, code):
    for kind, txt in (("begin", None), (None, code), ("separate", None), ("end", None)):
        if kind:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = txt
        run._r.append(e)


def _header(hdr, with_text=True):
    p = hdr.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if with_text:
        r = p.add_run(f"A Preprint – {DATE}")
        r.font.small_caps, r.font.size = True, Pt(9)


_header(sec.header)
for ft in (sec.footer, sec.first_page_footer):
    p = ft.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.font.size = Pt(9)
    _field(r, "PAGE")

body = doc.element.body


# ---- low-level helpers ---------------------------------------------------------------------------
def omml(tex):
    return tex2omml(tex)


def runs_into(p, runs, size=None, color=None):
    for item in runs:
        txt, o = (item, {}) if isinstance(item, str) else item
        for k, seg in enumerate(txt.split("$")):
            if k % 2:
                p._p.append(omml(seg))
            elif seg:
                r = p.add_run(seg)
                r.bold, r.italic = o.get("bold"), o.get("italic")
                if o.get("mono"):
                    r.font.name = "Consolas"
                if size or o.get("size"):
                    r.font.size = Pt(o.get("size", size))
                if color:
                    r.font.color.rgb = color
    return p


def border(p, side, sz, space=1):
    pPr = p._p.get_or_add_pPr()
    b = pPr.find(qn("w:pBdr"))
    if b is None:
        b = OxmlElement("w:pBdr")
        pPr.append(b)
    e = OxmlElement(f"w:{side}")
    for k, v in (("val", "single"), ("sz", str(sz)), ("space", str(space)), ("color", "000000")):
        e.set(qn(f"w:{k}"), v)
    b.append(e)


def para(runs, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, before=None, after=None, keep=False, indent=None):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    if before is not None:
        pf.space_before = Pt(before)
    if after is not None:
        pf.space_after = Pt(after)
    if keep:
        pf.keep_with_next = True
    if indent:
        pf.left_indent = pf.right_indent = Inches(indent)
    return runs_into(p, runs if isinstance(runs, (list, tuple)) else [runs], size)


def text(*runs):
    return para(list(runs))


def h1(t):
    p = para([(t, {"bold": True})], WD_ALIGN_PARAGRAPH.LEFT, 12, before=14, after=6, keep=True)
    return p


def h2(t):
    return para([(t, {"bold": True})], WD_ALIGN_PARAGRAPH.LEFT, 10.5, before=10, after=4, keep=True)


def h3(t):
    return para([(t, {"bold": True, "italic": True})], WD_ALIGN_PARAGRAPH.LEFT, 10, before=6, after=3, keep=True)


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(3)
        runs_into(p, it if isinstance(it, (list, tuple)) else [it])


def eq(tex, key):
    EQ[key] = len(EQ) + 1
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(4), Pt(6)
    pf.tab_stops.add_tab_stop(Inches(TEXT_W / 2), alignment=1)      # centre
    pf.tab_stops.add_tab_stop(Inches(TEXT_W), alignment=2)          # right
    p.add_run("\t")
    p._p.append(omml(tex))
    p.add_run(f"\t({EQ[key]})")
    return p


def E(k):
    return f"Eq. ({EQ[k]})"


def figure(key, path, width, caption):
    assert FN[key] == figure.n + 1, f"figure {key} out of order"
    figure.n += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(6), Pt(3)
    p.add_run().add_picture(os.path.join(FIG, path), width=Inches(width))
    cap = para([(f"Figure {FN[key]}: ", {}), caption], WD_ALIGN_PARAGRAPH.JUSTIFY, 9, after=10)
    cap.paragraph_format.left_indent = cap.paragraph_format.right_indent = Inches(0.25)


figure.n = 0


def _cell_border(cell, **sides):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders")
        tcPr.append(b)
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}")
        sz = sides.get(side)
        e.set(qn("w:val"), "single" if sz else "nil")
        if sz:
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:color"), "000000")
        b.append(e)


def table(key, caption, header, rows, widths, bold_rows=(), note=None, left_cols=1):
    """Booktabs-style table: caption above, thick top/bottom rules, thin rule under the header.
    A cell starting with '**' is bold; rows whose index is in bold_rows are bold throughout."""
    assert TN[key] == table.n + 1, f"table {key} out of order"
    table.n += 1
    para([(f"Table {TN[key]}: ", {}), caption], WD_ALIGN_PARAGRAPH.CENTER, 9, before=6, after=4, keep=True)
    t = doc.add_table(rows=len(rows) + 1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    n = len(rows)
    for j, col in enumerate(t.columns):
        col.width = Inches(widths[j])
    for i, row in enumerate([header] + rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Inches(widths[j])
            bold = i == 0 or (i - 1) in bold_rows
            if val.startswith("**"):
                val, bold = val[2:], True
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j < left_cols else WD_ALIGN_PARAGRAPH.CENTER
            pf = p.paragraph_format
            pf.space_before, pf.space_after, pf.line_spacing = Pt(1.5), Pt(1.5), 1.0
            if i < n:
                pf.keep_with_next = True
            runs_into(p, [(val, {"bold": bold})], 9)
            _cell_border(cell, top=12 if i == 0 else (6 if i == 1 else None), bottom=12 if i == n else None)
    if note:
        para([note], WD_ALIGN_PARAGRAPH.LEFT, 8, before=3, after=8).paragraph_format.left_indent = Inches(0.5)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


table.n = 0


def B(row):
    return ["**" + v for v in row]


# =================================================================================================
# title block
p = para([(TITLE, {"bold": True})], WD_ALIGN_PARAGRAPH.CENTER, 17, before=0, after=14)
border(p, "top", 24, 10)
border(p, "bottom", 6, 10)
p.paragraph_format.line_spacing = 1.15

at = doc.add_table(rows=1, cols=len(AUTHORS))
at.alignment = WD_TABLE_ALIGNMENT.CENTER
for j, (name, mail) in enumerate(AUTHORS):
    cell = at.cell(0, j)
    cell.width = Inches(3.0)
    q = cell.paragraphs[0]
    q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.space_after = Pt(0)
    runs_into(q, [(name, {"bold": True})], 11)
    for line in AFFIL:
        q.add_run().add_break()
        runs_into(q, [line], 9.5)
    q.add_run().add_break()
    runs_into(q, [(mail, {"mono": True})], 9)
para([("Advisor: ", {"bold": True}), ADVISOR + ", " + ", ".join(AFFIL)], WD_ALIGN_PARAGRAPH.CENTER, 9.5,
     before=8, after=10)

para([("Abstract", {"bold": True})], WD_ALIGN_PARAGRAPH.CENTER, 12, before=4, after=6, keep=True)
para(["Multi-label chest X-ray classification is usually solved by fine-tuning a whole convolutional network, "
      "which retrains every weight for each new configuration and compresses each radiograph into one global "
      "feature vector. We present Crop-then-Embed, a two-stage framework in which a frozen self-supervised "
      "foundation model is run once to cache patch-level tokens, and only a small classification head is trained "
      "afterwards. The framework has three components: (1) a token cache that stores the CLS token and an 8×8 "
      "grid of pooled patch tokens from RAD-DINO for every image, so that every later experiment reuses the same "
      "features; (2) a label-query attention (LQA) head, in which each of the 14 findings owns a learned query "
      "that cross-attends to the patch tokens, recovering the spatial evidence that a CLS-token classifier "
      "discards; and (3) a strict evaluation protocol on the official NIH ChestX-ray14 split with patient-wise "
      "validation, three random seeds, paired bootstrap tests and external validation on radiologist-labelled "
      "VinDr-CXR images from Vietnam. The LQA head reaches a mean AUROC of 0.827 ± 0.001 (vs. 0.808 for "
      "end-to-end DenseNet-121 fine-tuning; paired bootstrap p < 0.001) and improves all 14 findings, while "
      "training only 0.76 M parameters. Without any retraining it reaches 0.906 on VinDr-CXR (vs. 0.873), so the "
      "advantage grows off-site. Under the same head, RAD-DINO outperforms the larger CheXFound encoder (0.818), "
      "and a validation-weighted ensemble of the two frozen encoders reaches 0.834 on NIH and 0.915 on "
      "VinDr-CXR. Attention maps of the label queries localise plausible regions and also reveal a chest-drain "
      "shortcut for pneumothorax."], size=10, indent=0.5, after=6)
para([("Keywords ", {"bold": True}), "Chest X-ray · Foundation models · RAD-DINO · Attention pooling · "
      "Multi-label classification · External validation"], WD_ALIGN_PARAGRAPH.LEFT, 10, after=8, indent=0.5)

# =================================================================================================
h1("1  Introduction")
text("Chest radiography is the most frequently performed imaging examination, and reading it is a high-volume task "
     "in which subtle findings are easily missed. Since the release of NIH ChestX-ray14 " + c("wang") + ", automated "
     "multi-label classification of 14 thoracic findings has become a standard benchmark for medical deep "
     "learning. The dominant recipe, popularised by CheXNet " + c("chexnet") + ", fine-tunes an ImageNet-pretrained "
     "convolutional network end-to-end on the target data. On the official test split this recipe has improved "
     "from 0.745 mean AUROC " + c("wang") + " to 0.807–0.823 " + c("guendel", "sdfn", "dualchexnet", "swinchex") + ".")
text("Two properties of this recipe limit it. First, every change to the preprocessing, the head or the loss "
     "retrains all weights of the network, so the pretrained representation is rewritten for each configuration "
     "and a systematic comparison of design choices is laborious. Second, the network ends in global average "
     "pooling, so each image is reduced to one vector before classification, although many findings — a nodule, "
     "a small pneumothorax, a blunted costophrenic angle — occupy a small part of the image.")
text("Self-supervised foundation models trained on large collections of chest radiographs, such as RAD-DINO " +
     c("raddino") + " and CheXFound " + c("chexfound") + ", offer an alternative: the encoder can be kept frozen and "
     "used as a feature extractor, and only a light classifier is trained. Earlier work showed that frozen chest "
     "X-ray embeddings can be reused to build classifiers for new tasks " + c("sellergren") + ". However, most "
     "frozen-encoder pipelines classify from the global CLS token, and recent evidence shows that a CLS-token "
     "linear probe can lose the signal of small lesions almost entirely, whereas patch tokens retain it " +
     c("smallsig") + ".")
text("Despite this, frozen foundation models have rarely been evaluated on the official ChestX-ray14 split together "
     "with a head that reads their patch tokens. CheXFound proposes such a head (GLoRI) but reports CXR-LT and "
     "CheXpert results rather than ChestX-ray14 " + c("chexfound") + "; an attention-pooling adapter on a frozen "
     "RAD-DINO has been analysed on MIMIC-CXR " + c("gupta") + ". In our own first version of this project, a "
     "frozen RAD-DINO with an MLP head on the CLS token reached 0.802, significantly below fine-tuning (0.808), and "
     "lung cropping — a common way to focus the model on the relevant region — did not close the gap, because "
     "RAD-DINO's CLS token is almost invariant to the crop.")
text("To overcome these limitations, we develop Crop-then-Embed (" + F("overview") + "). Our contributions are:")
bullets([[("Reusable token cache. ", {"bold": True}),
          "A frozen RAD-DINO encoder is run once per dataset, and its CLS token and an 8×8 grid of average-pooled "
          "patch tokens are stored as a 65×768 half-precision array per image. Every later experiment reads only "
          "this cache, so the head can be retrained with new seeds, settings or label sets without running the "
          "encoder again."],
         [("Label-query attention head. ", {"bold": True}),
          "Following query-based multi-label decoders " + c("mldecoder", "q2l") + ", each finding owns a learned "
          "query vector that cross-attends to the 64 patch tokens, followed by a feed-forward block, a per-label "
          "classifier and a linear skip path from the CLS token. The head has 0.76 M parameters and produces one "
          "attention map per finding."],
         [("Strict, reproducible evaluation. ", {"bold": True}),
          "All results use the official NIH test split with patient-wise validation, three seeds, bootstrap "
          "confidence intervals and paired bootstrap tests. Models trained on NIH are applied unchanged to "
          "VinDr-CXR " + c("vindr") + ", and the same head is trained on CheXFound tokens to test whether the "
          "result depends on the encoder."]])
figure("overview", "diagrams/fig1_overview_v2.png", 6.5,
       "Overview of Crop-then-Embed. Stage I (frozen, run once per dataset) optionally crops the lungs, encodes the "
       "image with RAD-DINO and caches the CLS token together with 8×8 pooled patch tokens. Stage II (the only "
       "trained part) is the label-query attention head: 14 learned queries cross-attend to the patch tokens and "
       "are combined with a linear skip from the CLS token to give one probability per finding.")

text("The rest of the paper is organised as follows. Section 2 reviews related work and positions our study. "
     "Section 3 describes the two stages of Crop-then-Embed and the label-query attention head. Section 4 defines "
     "the datasets, the research questions, the compared models and the evaluation protocol, and Section 5 answers "
     "each question in turn. Section 6 discusses the findings and their limitations, and Section 7 concludes.")

# =================================================================================================
h1("2  Related Work")
text("Crop-then-Embed builds on four lines of work: supervised classifiers trained end-to-end on ChestX-ray14 "
     "(Section 2.1), self-supervised foundation models for chest radiographs (Section 2.2), query-based "
     "classification heads that read spatial features (Section 2.3), and studies of lung cropping, generalisation "
     "and shortcut learning (Section 2.4). Section 2.5 positions our study among them (" + T("related") + ").")
h2("2.1  Chest X-ray classification on ChestX-ray14")
text("Wang et al. " + c("wang") + " released ChestX-ray14 with labels mined from radiology reports and an official "
     "patient-wise test split, and reported 0.745 mean AUROC with an ImageNet ResNet-50. CheXNet " + c("chexnet") +
     " fine-tuned a DenseNet-121 " + c("densenet") + " and reported 0.841, but on a random split that is not "
     "comparable with the official one. On the official split, Baltruschat et al. " + c("baltruschat") + " compared "
     "architectures and the use of patient metadata (0.806 with a ResNet-38), and Guendel et al. " + c("guendel") + " trained a "
     "DenseNet-121 on full-resolution images (0.807). SDFN " + c("sdfn") + " fuses features of the full image and of a "
     "segmented lung crop (0.815), and DualCheXNet " + c("dualchexnet") + " fuses two asymmetric networks (0.823). "
     "SwinCheX " + c("swinchex") + " replaced the CNN by a Swin transformer (0.810), and Xiao et al. " + c("mae") +
     " showed that masked-autoencoder pretraining of a ViT-S on chest radiographs reaches 0.823. A recent "
     "benchmark " + c("seela") + " re-ran these recipes under one protocol and obtained 0.808 for DenseNet-121 — "
     "the same value as our fine-tuning baseline — and 0.828 for a fine-tuned EVA-X-S.")
text("The improvements in this line of work come from three sources: a stronger backbone (from ResNet and "
     "DenseNet to Swin transformers and ViTs), additional input such as a lung crop " + c("sdfn") + " or patient "
     "metadata " + c("baltruschat") + ", and better pretraining of the backbone " + c("mae", "evax") + ". In every "
     "case the whole network is optimised on the NIH training set, and every new design choice requires training "
     "it again. Two properties of the benchmark also matter when these numbers are compared. First, the labels "
     "were extracted from reports by natural-language processing rather than assigned by radiologists reading the "
     "images, so some of them are wrong or missing, which limits the attainable AUROC. Second, many papers "
     "evaluate on random splits of their own; results on different splits are not directly comparable, so we "
     "compare only with numbers obtained on the official test_list.txt split (Section 5.2).")
h2("2.2  Foundation models for chest radiographs")
text("DINOv2 " + c("dinov2") + " learns image features without labels by self-distillation between views of the "
     "same image. RAD-DINO " + c("raddino") + " applies this recipe to chest radiographs from five public datasets "
     "(including NIH images, without labels) with a ViT-B/14 " + c("vit") + ", and showed that image-only "
     "pretraining matches or exceeds text-supervised encoders. CheXFound " + c("chexfound") + " scales the backbone "
     "to ViT-L/16 at 512 px, and RayDINO " + c("raydino") + " also uses DINOv2-style training on radiographs. "
     "EVA-X " + c("evax") + " combines masked image modelling with contrastive learning and reports 0.833–0.835 on "
     "ChestX-ray14 after full fine-tuning. BiomedCLIP " + c("biomedclip") + " is a vision–language model trained "
     "on figure–caption pairs from PubMed, of which only a fraction are radiographs. Sellergren et al. " +
     c("sellergren") + " showed that frozen chest X-ray embeddings can be reused to train accurate classifiers "
     "for new tasks.")
text("Foundation models are usually evaluated in one of two regimes. In linear probing the encoder is frozen and a "
     "linear classifier is fitted on its global embedding — the CLS token or the average of the patch tokens " +
     c("dinov2") + ". In fine-tuning all weights are updated for the target task. Probing isolates the quality of "
     "the representation but only sees one global vector per image; fine-tuning usually gives the best accuracy "
     "but turns the general-purpose encoder into a task-specific one. Our approach sits between the two: the "
     "encoder stays frozen as in probing, but the head reads all patch tokens and can therefore use spatial "
     "information that a global probe discards.")
h2("2.3  Query-based heads and attention pooling")
text("Global average pooling and CLS-token classifiers summarise an image in one vector. Query2Label " + c("q2l") +
     " and ML-Decoder " + c("mldecoder") + " instead give each label a learnable query that attends to the spatial "
     "feature map through a transformer decoder " + c("vaswani") + ", which improved multi-label benchmarks on "
     "natural images. In chest radiography, CheXFound's GLoRI head " + c("chexfound") + " combines label queries "
     "with a global token on a frozen encoder and improved over a linear probe by 3.1–3.2 AUROC points on CXR-LT "
     "and CheXpert. Gupta et al. " + c("gupta") + " compared a linear head, an MLP and multi-layer attention "
     "pooling on a frozen RAD-DINO for MIMIC-CXR and found attention pooling best for every finding. Muthyala et "
     "al. " + c("smallsig") + " showed with controlled perturbations that CLS-token probes of five frozen "
     "foundation models are near chance on small lesions while patch-level probes are not.")
text("The query mechanism goes back to the object queries of DETR " + c("detr") + ", in which a fixed set of "
     "learned vectors attends to an image feature map and each vector specialises in one output. In multi-label "
     "classification the outputs are the labels: the query of a label learns which features are evidence for it, "
     "and its attention weights show where it looked. Compared with global pooling, this adds only the query "
     "vectors and one attention layer, but lets different labels use different parts of the image. Query2Label "
     "and ML-Decoder train this head together with the backbone; we use a single decoder layer, add a linear skip "
     "from the CLS token, and apply it to cached tokens of an encoder that is never updated.")
h2("2.4  Lung cropping, generalisation and shortcuts")
text("Restricting the input to the lung field is a common preprocessing step: SDFN " + c("sdfn") + " uses a "
     "segmentation network to crop the lungs, and the TorchXRayVision library " + c("xrv") + " provides a PSPNet " +
     c("pspnet") + " trained on ChestX-Det " + c("chestdet") + " for anatomical segmentation. Chest X-ray models are "
     "known to generalise poorly across hospitals " + c("zech") + " and to exploit shortcuts such as laterality "
     "markers " + c("degrave") + " or chest drains for pneumothorax " + c("oakden") + ". VinDr-CXR " + c("vindr") +
     " provides radiologist-labelled images from two Vietnamese hospitals and is therefore a useful external test "
     "for models trained on NIH data.")
text("Shortcuts are hard to detect from accuracy alone, because a shortcut that is present in both the training "
     "and the test data raises the test score. Explanations that show where a model looks are one way to find "
     "them. A head that pools features through per-label attention produces such an explanation as part of its "
     "forward pass, without a separate saliency method; we use it in Section 5.6.")
h2("2.5  Positioning of this work")
text(T("related") + " contrasts the closest methods along four axes: how the encoder is trained for the target "
     "task, how the classifier reads the encoder's features, whether results are reported on the official "
     "ChestX-ray14 split, and whether the model is tested on an external dataset. Fine-tuned CNNs and transformers "
     "report official-split results but train the whole network and read a single global vector. CheXFound's "
     "GLoRI head and the attention pooling of Gupta et al. read the patch tokens of a frozen encoder, but are "
     "evaluated on other datasets. To our knowledge, a frozen foundation encoder with a label-query head has not "
     "been evaluated on the official ChestX-ray14 split together with external validation; this is the gap our "
     "study addresses.")
table("related", "Positioning of the closest related methods. FT: encoder fine-tuned for the task; frozen: encoder "
      "not updated. Our method in bold.",
      ["Method", "Encoder", "Encoder training", "Readout", "Official CXR14 split / external test"],
      [["Wang et al. " + c("wang"), "ResNet-50", "FT", "global pooling", "yes / no"],
       ["CheXNet " + c("chexnet"), "DenseNet-121", "FT", "global pooling", "no (random split) / no"],
       ["SDFN " + c("sdfn"), "CNN, full + lung crop", "FT", "fused global features", "yes / no"],
       ["DualCheXNet " + c("dualchexnet"), "two CNNs", "FT", "fused global features", "yes / no"],
       ["SwinCheX " + c("swinchex"), "Swin transformer", "FT", "global pooling", "yes / no"],
       ["Medical MAE " + c("mae"), "ViT-S", "MAE pretraining + FT", "global token", "yes / no"],
       ["EVA-X " + c("evax"), "ViT", "self-supervised + FT", "global token", "unclear / no"],
       ["CheXFound GLoRI " + c("chexfound"), "ViT-L/16", "frozen", "label queries + global token",
        "no (CXR-LT, CheXpert)"],
       ["Gupta et al. " + c("gupta"), "RAD-DINO", "frozen", "attention pooling", "no (MIMIC-CXR)"],
       ["Muthyala et al. " + c("smallsig"), "five foundation models", "frozen", "CLS vs. patch probes",
        "no (controlled perturbations)"],
       ["Crop-then-Embed", "RAD-DINO, CheXFound", "frozen", "label queries + CLS skip",
        "yes / yes (VinDr-CXR)"]],
      [1.5, 1.25, 1.0, 1.35, 1.4], bold_rows=(10,))

# =================================================================================================
h1("3  Method")
text("Crop-then-Embed separates what is computed once from what is learned for each experiment (" +
     F("overview") + "). Stage I contains only frozen, pretrained models: an optional lung crop (Section 3.2) and "
     "the RAD-DINO encoder, whose patch tokens are pooled and stored in a token cache (Section 3.3). Stage II "
     "trains the label-query attention head on the cached tokens (Sections 3.4 and 3.5). Section 3.6 describes the "
     "baselines, which share the same cache wherever possible so that differences can be attributed to the head.")
h2("3.1  Problem formulation")
text("Let $\\mathbf{x}$ be a frontal chest radiograph and $\\mathbf{y} \\in \\{0,1\\}^{C}$ its labels for "
     "$C = 14$ findings; an image may carry several findings or none. A model outputs probabilities "
     "$\\mathbf{p} \\in [0,1]^{C}$. Crop-then-Embed factorises the model as "
     "$\\mathbf{p} = \\sigma(g_{\\theta}(\\phi(\\mathbf{x})))$, where $\\phi$ is a frozen encoder followed by a "
     "fixed pooling step and $g_{\\theta}$ is a small trainable head. Because $\\phi$ has no trainable "
     "parameters, $\\phi(\\mathbf{x})$ is computed once for every image and stored (Stage I in " + F("overview") +
     "); all training and model selection act on $\\theta$ only (Stage II).")
text("The design rests on two assumptions. First, a foundation model pretrained on a large and diverse collection "
     "of radiographs already produces features that separate the findings, so the remaining task is to read "
     "these features in the right places rather than to relearn them. Second, the right place differs between "
     "findings — the heart for Cardiomegaly, the costophrenic angles for Effusion, the lung periphery for "
     "Pneumothorax — so a single global summary is not sufficient. The token cache addresses the first point and "
     "the label queries the second.")
h2("3.2  Lung crop (optional)")
text("A PSPNet " + c("pspnet") + " from TorchXRayVision " + c("xrv") + ", trained on ChestX-Det " + c("chestdet") +
     ", segments 14 anatomical structures at 512×512 pixels. The lung mask is the union of the left- and "
     "right-lung channels thresholded at 0.5; its bounding box is enlarged by 8% on each side, mapped back to the "
     "original resolution and padded to a square. When the box covers less than 15% of the image, which signals a "
     "segmentation failure, the full image is used instead. This fallback occurred for 320 of the 112,120 NIH "
     "images (0.29%) and for none of the VinDr-CXR images; on average the box keeps 65% of the image area.")
text("Crops are used in three ways in the experiments: as the only input of a frozen encoder (crop view); for the "
     "MLP heads, by concatenating the embedding of the full image with that of the crop (full+crop view), which "
     "doubles the input dimension of the head; and for fine-tuning, where the crop replaces the image before it "
     "is resized to 224×224. As Section 5.5 shows, cropping does not help RAD-DINO, so the final token cache is "
     "built from full images.")
h2("3.3  Frozen encoder and token cache")
text("RAD-DINO " + c("raddino") + " is a ViT-B/14 " + c("vit") + " with 12 transformer blocks and embedding "
     "dimension $D = 768$. Each image is read as an 8-bit grayscale array, resized to 518×518 pixels with "
     "bilinear, anti-aliased interpolation, replicated to three channels and normalised with the mean and "
     "standard deviation of the encoder's image processor; no augmentation is applied, so the cache is "
     "deterministic. The image is split into a 37×37 grid of 14×14-pixel patches, and the frozen encoder returns a "
     "CLS token $\\mathbf{c} \\in \\mathbb{R}^{768}$ and a patch map $\\mathbf{Z} \\in \\mathbb{R}^{37 \\times 37 "
     "\\times 768}$ from its last layer. To obtain a compact representation, we average-pool $\\mathbf{Z}$ to an "
     "8×8 grid $\\bar{\\mathbf{P}}$ and cache, for every image, the token matrix")
eq(r"\mathbf{T} = \left[\mathbf{c};\, \bar{\mathbf{P}}_{1,1};\, \dots;\, \bar{\mathbf{P}}_{8,8}\right] "
   r"\in \mathbb{R}^{65 \times 768}", "cache")
text("in half precision. Row 0 is the CLS token and rows 1–64 run over the 8×8 grid row by row, from the top left "
     "to the bottom right of the image, so each pooled token summarises a fixed 1/64 region of the radiograph. "
     "This grid is coarse, but it keeps the heart, the hila, the apices and the costophrenic angles in separate "
     "tokens; finer grids are left for future work (Section 6.3). The cache is computed once, without gradients. "
     "Its rows follow the dataset index, and an index file written next to it is checked before every training "
     "run so that tokens and labels cannot be misaligned. Because the cache does not depend on the labels, the "
     "same cache serves every head and every seed; VinDr-CXR images receive their own cache, built with exactly "
     "the same procedure, and CheXFound tokens are cached in the same 65-token layout (Section 4.5).")
h2("3.4  Label-query attention head")
figure("head", "diagrams/fig2_head_v2.png", 6.5,
       "The label-query attention (LQA) head. Cached patch tokens are projected to keys and values; 14 learned "
       "label queries cross-attend to them, pass through Add & Norm and an FFN and are scored by per-label "
       "classifiers, to which a linear skip from the CLS token is added. Each row of the attention matrix A becomes "
       "an attention map for one finding (bottom: real maps of the trained head on NIH test images). The "
       "probability bars are illustrative.")
text("The head (" + F("head") + ") maps a cached token matrix $\\mathbf{T}$ to one logit for each of the $C = 14$ "
     "findings. All tokens are layer-normalised and split into the CLS token $\\tilde{\\mathbf{c}}$ and the 64 "
     "patch tokens $\\tilde{\\mathbf{P}} \\in \\mathbb{R}^{64 \\times 768}$. The patch tokens are projected to the "
     "head width $d = 256$ and given learned position embeddings $\\mathbf{E}_h$; they serve as keys and values:")
eq(r"\mathbf{K} = \mathbf{V} = \tilde{\mathbf{P}}\mathbf{W}_p + \mathbf{b}_p + \mathbf{E}_h", "proj")
text("with $\\mathbf{W}_p \\in \\mathbb{R}^{768 \\times 256}$ and $\\mathbf{E}_h \\in \\mathbb{R}^{64 \\times "
     "256}$. Each finding $c$ owns a learned query $\\mathbf{q}_c \\in \\mathbb{R}^{256}$, and the queries form "
     "$\\mathbf{Q} \\in \\mathbb{R}^{14 \\times 256}$. Multi-head cross-attention " + c("vaswani") + " with $H = 8$ "
     "heads of width $d_k = 32$ lets each query collect evidence from the patches:")
eq(r"\mathbf{A}_h = \mathrm{softmax}\left(\frac{\mathbf{Q}\mathbf{W}_h^{Q}\left(\mathbf{K}\mathbf{W}_h^{K}"
   r"\right)^{\top}}{\sqrt{d_k}}\right)", "attn")
eq(r"\mathbf{O} = \left[\mathbf{A}_1\mathbf{V}\mathbf{W}_1^{V};\, \dots;\, \mathbf{A}_H\mathbf{V}"
   r"\mathbf{W}_H^{V}\right]\mathbf{W}^{O}", "mha")
text("Row $c$ of $\\mathbf{A}_h \\in \\mathbb{R}^{14 \\times 64}$ is the distribution of finding $c$'s attention "
     "over the 64 patches; averaged over the heads and reshaped to 8×8, it gives the attention maps of Section "
     "5.6. The attended features pass through a residual layer normalisation and a feed-forward block "
     "(256 → 512 → 256, GELU):")
eq(r"\mathbf{H} = \mathrm{LN}(\mathbf{Q} + \mathbf{O}), \quad \mathbf{H}' = \mathbf{H} + "
   r"\mathrm{FFN}(\mathbf{H})", "ffn")
text("Row $c$ of $\\mathbf{H}'$, written $\\mathbf{h}'_c$, represents finding $c$. Each finding has its own linear "
     "classifier, and a linear skip path from the CLS token adds a global estimate:")
eq(r"s_c = \mathbf{w}_c^{\top}\mathbf{h}'_c + b_c + \left(\mathbf{W}_s\tilde{\mathbf{c}} + "
   r"\mathbf{b}_s\right)_c", "logit")
text("and the predicted probability is $p_c = \\sigma(s_c)$. The skip path lets the head fall back to the global "
     "representation for findings that depend on the whole thorax, while the queries add localised evidence. "
     "Dropout of 0.1 is applied to the attention weights, after the attention output, inside the feed-forward "
     "block and on the CLS token of the skip path.")
text("Intuitively, each query is a learned prototype of what evidence for its finding looks like in the encoder's "
     "feature space. The scaled dot product with the 64 keys measures how strongly each region matches that "
     "evidence, the softmax turns the scores into weights that sum to one, and the weighted average of the values "
     "is the finding's own pooled representation. Mean pooling of the patch tokens corresponds to the special case "
     "of uniform weights (1/64 for every patch), and the CLS-token MLP ignores the patch tokens altogether; the "
     "head therefore generalises both baselines of Section 3.6, which is exactly what the ablation in Section 5.5 "
     "tests. " + T("params") + " breaks the 759,324 trainable parameters down (828,956 for CheXFound, where "
     "$D = 1024$): the patch projection, the attention layer and the feed-forward block account for 95% of them, "
     "whereas the 14 label queries themselves need only 3,584.")
table("params", "Trainable parameters of the LQA head on RAD-DINO tokens (D = 768, d = 256, C = 14 findings, 64 "
      "patch tokens).",
      ["Component", "Shape", "Parameters"],
      [["Input LayerNorm", "2 × 768", "1,536"],
       ["Patch projection", "768 × 256 + 256", "196,864"],
       ["Position embeddings", "64 × 256", "16,384"],
       ["Label queries", "14 × 256", "3,584"],
       ["Cross-attention (Q, K, V, output projections)", "4 × (256 × 256 + 256)", "263,168"],
       ["Add & Norm", "2 × 256", "512"],
       ["Feed-forward block", "256 × 512 + 512 + 512 × 256 + 256", "262,912"],
       ["Per-label classifiers", "14 × 256 + 14", "3,598"],
       ["CLS skip path", "768 × 14 + 14", "10,766"],
       ["Total", "", "759,324"]],
      [2.6, 2.2, 1.0], bold_rows=(9,))
h2("3.5  Training objective and optimisation")
text("All heads and the fine-tuned network are trained with binary cross-entropy over the 14 findings, treated as "
     "independent binary problems:")
eq(r"\mathcal{L} = -\frac{1}{NC}\sum_{i,c}\left[y_{ic}\log p_{ic} + \bar{y}_{ic}\log\bar{p}_{ic}\right]", "bce")
text("where $y_{ic} \\in \\{0, 1\\}$ is the label of finding $c$ for image $i$, $\\bar{y}_{ic} = 1 - y_{ic}$, "
     "$\\bar{p}_{ic} = 1 - p_{ic}$ and $N$ the mini-batch size. No class weighting is used: the primary metric, "
     "AUROC, depends only on the ranking of the scores and is not affected by the label prevalence.")
text("The head is optimised with AdamW " + c("adamw") + " and a cosine learning-rate schedule on mini-batches of "
     "cached tokens, in a shuffled order that depends on the seed. After every epoch the mean AUROC on the NIH "
     "validation set is computed; the weights of the best epoch are kept, and training stops when the validation "
     "mAUROC has not improved for five consecutive epochs (eight for the MLP heads). Model selection therefore "
     "uses the validation mAUROC, never the loss and never a test set. The exact settings are listed in Section 4.5.")
h2("3.6  Baselines")
text("To isolate the effect of the head, we train two further heads on the same token cache: an MLP on the CLS "
     "token, and an MLP on the CLS token concatenated with the mean of the patch tokens, as in DINOv2 linear "
     "evaluation " + c("dinov2") + ". Both standardise their input with training-set statistics and use one hidden "
     "layer of 512 units with GELU and dropout 0.3; a linear head with the same standardisation is used in the "
     "cropping experiments. The same heads are applied to the CLS embeddings of three other frozen encoders — "
     "ImageNet DenseNet-121 (1024-d), the CheXpert-trained DenseNet-121 of TorchXRayVision (1024-d; its weights "
     "trained on NIH labels are excluded to avoid label leakage) and BiomedCLIP (512-d) — on full images, lung "
     "crops and their concatenation.")
text("The end-to-end baseline fine-tunes all 6.97 M parameters of an ImageNet DenseNet-121 " + c("densenet") +
     " with a 14-way output, as in CheXNet " + c("chexnet") + ". It is trained on 224×224 inputs with random "
     "resized crops (scale 0.85–1) and rotations of up to ±7°, using Adam with a one-cycle schedule for eight "
     "epochs, and the epoch with the best validation mAUROC is kept. Finally, ensembles average the predicted "
     "probabilities of two models with a weight chosen on the validation set (Section 4.4).")

# =================================================================================================
h1("4  Experimental Setup")
text("This section defines the data (Section 4.1), the questions that the experiments answer (Section 4.2), the "
     "compared models (Section 4.3), the evaluation protocol and metrics (Section 4.4) and the implementation "
     "(Section 4.5).")
h2("4.1  Datasets")
text("NIH ChestX-ray14 " + c("wang") + " contains 112,120 frontal radiographs of 30,805 patients with 14 binary "
     "labels mined from radiology reports (" + F("data") + "a,b). We use the official split: the 25,596 images "
     "listed in test_list.txt form the test set, and the remaining images are divided by patient ID into training "
     "(78,235 images) and validation (8,289 images; 10% of patients, seed 0), so that no patient appears in two "
     "sets (checked by an assertion in the code). The test set is used once per model, after all choices have been "
     "made on validation. The findings are strongly imbalanced: Infiltration is positive in 19,894 images and "
     "Hernia in 227 (" + F("data") + "b).")
text("VinDr-CXR " + c("vindr") + " is used only for external testing. We use the 15,000 training images of the "
     "VinBigData challenge, acquired at two hospitals in Hanoi and each read independently by three radiologists. "
     "An image-level label is positive when at least two of the three radiologists marked the finding, which "
     "removes findings seen by a single reader. The images are processed exactly like the NIH images. " +
     T("data") + " summarises the four sets.")
table("data", "Data used in this study.", ["Set", "Images", "Labels", "Use"],
      [["NIH train", "78,235", "14, report-mined", "train heads / fine-tune"],
       ["NIH validation", "8,289", "14, report-mined", "early stopping, ensemble weight"],
       ["NIH test (official)", "25,596", "14, report-mined", "evaluation"],
       ["VinDr-CXR", "15,000", "9, ≥ 2 of 3 radiologists", "external test only"]],
      [1.45, 0.8, 1.6, 2.1])
figure("data", "arxiv/fig_data.png", 6.5,
       "Data. (a) Example NIH test radiographs with their report-mined labels; an image can carry several "
       "findings. (b) Number of positive images per finding in NIH ChestX-ray14. (c) Positives of the nine "
       "findings shared with VinDr-CXR (label = at least two of three radiologists).")
text("Nine VinDr-CXR classes correspond to NIH findings (" + T("mapping") + "). For eight of them a single NIH "
     "output is used; for the merged Nodule/Mass class the score is the larger of the Mass and Nodule "
     "probabilities. The remaining NIH findings — Pneumonia, Edema, Emphysema and Hernia — have no counterpart "
     "among the VinBigData classes and are not evaluated externally. To compare like with like, we also report "
     "NIH-9, the mean NIH test AUROC over the same nine findings. Atelectasis and Pneumothorax have fewer than 70 "
     "positives in VinDr-CXR, so their per-finding AUROC is noisy.")
table("mapping", "Mapping of NIH outputs to the nine VinDr-CXR findings used for external validation.",
      ["VinDr-CXR finding", "Model score from NIH output(s)", "Positives"],
      [["Cardiomegaly", "Cardiomegaly", "1,817"],
       ["Pulmonary fibrosis", "Fibrosis", "1,017"],
       ["Pleural thickening", "Pleural thickening", "882"],
       ["Pleural effusion", "Effusion", "634"],
       ["Nodule/Mass", "max(Nodule, Mass)", "405"],
       ["Infiltration", "Infiltration", "245"],
       ["Consolidation", "Consolidation", "121"],
       ["Atelectasis", "Atelectasis", "62"],
       ["Pneumothorax", "Pneumothorax", "58"]],
      [1.9, 2.4, 1.0])
h2("4.2  Research questions")
text("The experiments are organised around five research questions, each answered in one part of Section 5:")
bullets([[("RQ1 — Accuracy. ", {"bold": True}),
          "Does a label-query head on frozen RAD-DINO tokens outperform end-to-end fine-tuning of DenseNet-121 on "
          "the official NIH split, and where does it stand among published results? (Sections 5.1 and 5.2)"],
         [("RQ2 — Generalisation. ", {"bold": True}),
          "Does the advantage hold on radiographs from other hospitals, labelled by radiologists, without "
          "retraining? (Section 5.3)"],
         [("RQ3 — Robustness. ", {"bold": True}),
          "Is the result stable across random seeds, and do the models make different errors that an ensemble can "
          "exploit? (Section 5.4)"],
         [("RQ4 — Ablation. ", {"bold": True}),
          "Which component causes the gain: the head design, the lung crop or the choice of encoder? "
          "(Section 5.5)"],
         [("RQ5 — Interpretability. ", {"bold": True}),
          "Do the label queries attend to plausible regions, and can their attention maps reveal shortcuts? "
          "(Section 5.6)"]])
h2("4.3  Compared models")
text("All models are trained on the NIH training set and selected on the NIH validation set. They fall into five "
     "groups:")
bullets([[("Frozen CNN and vision–language encoders + linear/MLP head: ", {"bold": True}),
          "ImageNet DenseNet-121, CheXpert DenseNet-121 and BiomedCLIP, with full images, lung crops or both."],
         [("Frozen RAD-DINO + global heads: ", {"bold": True}),
          "linear and MLP heads on the CLS token (full, crop, full+crop) and an MLP on the CLS token plus the mean "
          "patch token."],
         [("Frozen RAD-DINO + LQA head: ", {"bold": True}),
          "the proposed head on the cached tokens, trained with seeds 0, 1 and 2."],
         [("Frozen CheXFound: ", {"bold": True}),
          "the same three heads (MLP on CLS, MLP on CLS + mean patch, LQA with three seeds) on CheXFound tokens, "
          "to test whether the result depends on the encoder."],
         [("End-to-end and ensembles: ", {"bold": True}),
          "DenseNet-121 fine-tuned on full images and on lung crops; validation-weighted ensembles of RAD-DINO LQA "
          "with fine-tuning and with CheXFound LQA."]])
h2("4.4  Evaluation protocol and metrics")
text(F("protocol") + " summarises the protocol. For each finding $c$, the area under the ROC curve " + c("hanley") +
     " is the probability that a positive test image is scored above a negative one:")
eq(r"\mathrm{AUROC}_c = \frac{1}{n_c^{+} n_c^{-}}\sum_{i,j}\mathrm{I}\left[p_{ic} > p_{jc}\right]", "auroc")
text("where $\\mathrm{I}[\\cdot]$ is the indicator function, $i$ runs over the $n_c^{+}$ positive and $j$ over the $n_c^{-}$ negative test images (ties count one "
     "half). The primary metric, mAUROC, is the unweighted mean over the 14 NIH findings or the 9 VinDr-CXR "
     "findings, so rare findings count as much as frequent ones. Its 95% confidence interval comes from 1,000 "
     "bootstrap resamples of the test images " + c("efron") + ". Two models A and B are compared with a paired "
     "bootstrap: on every resample $b$ both are scored on the same images, giving the difference "
     "$\\Delta^{(b)} = m_A^{(b)} - m_B^{(b)}$ of their mAUROCs, and")
eq(r"p = 2\min\left(\hat{P}\left[\Delta^{(b)} \leq 0\right],\, \hat{P}\left[\Delta^{(b)} \geq 0\right]\right)",
   "pval")
text("where $\\hat{P}$ is the frequency over the 1,000 resamples. We report the observed difference with the "
     "2.5–97.5 percentile interval of $\\Delta^{(b)}$. Because the resamples are shared, the test accounts for the "
     "correlation between two models scored on the same images.")
text("Four further rules complete the protocol. (i) The LQA heads are trained with three seeds and reported as "
     "mean ± standard deviation; single-seed models are reported with their bootstrap CI. (ii) Ensembles average "
     "the probabilities of two models, $w\\,p^{A} + (1-w)\\,p^{B}$, with $w \\in \\{0, 0.1, \\dots, 1\\}$ chosen on "
     "NIH validation and applied unchanged to NIH test and VinDr-CXR. (iii) On VinDr-CXR no model is retrained, "
     "recalibrated or re-thresholded. (iv) To explain the effect of cropping we report the cosine similarity "
     "between the full-image and crop embeddings of each image, after centring each view by its dataset mean. "
     "Agreement between models is measured by the Spearman correlation of their test scores, averaged over the "
     "findings.")
figure("protocol", "arxiv/fig_protocol.png", 6.5,
       "Evaluation protocol. NIH is split by patient; the validation set is used for early stopping and ensemble "
       "weights only, and the official test set once per model. Every LQA head is trained with three seeds. "
       "Models trained on NIH are applied to VinDr-CXR without retraining, after mapping the 14 NIH outputs to the "
       "9 shared findings. All mAUROCs carry bootstrap confidence intervals, and pairs of models are compared with "
       "a paired bootstrap test.")
h2("4.5  Implementation details")
text("The code is a single Python module (PyTorch) from which every experiment notebook is generated, so all "
     "experiments share one implementation. All models were run on NVIDIA T4 GPUs with mixed precision. " +
     T("settings") + " lists the hyper-parameters. None of them was tuned on the test set; the LQA head's settings "
     "were fixed before its first run and were not tuned afterwards. CheXFound " + c("chexfound") + " (ViT-L/16 "
     "with four register tokens and SwiGLU feed-forward layers) is built with the official DINOv2 code and loaded "
     "strictly from the released weights. Its input is 512×512 with per-image min–max scaling and ImageNet "
     "normalisation, as in the authors' evaluation transform; its 32×32 patch grid is pooled to the same 8×8 grid "
     "and the register tokens are discarded, which gives the same 65-token layout as for RAD-DINO.")
table("settings", "Training settings.", ["", "LQA head", "MLP head", "DenseNet-121 fine-tuning"],
      [["Input", "cached tokens 65×768", "cached vector", "224×224 image"],
       ["Trainable parameters", "0.76 M", "0.40–0.79 M", "6.97 M"],
       ["Optimiser", "AdamW " + c("adamw") + ", lr 5×10⁻⁴, wd 0.05", "AdamW, lr 10⁻³, wd 10⁻⁴", "Adam, lr 10⁻⁴"],
       ["Schedule", "cosine, ≤ 30 epochs", "cosine, ≤ 60 epochs", "one-cycle, 8 epochs"],
       ["Batch size", "256", "1,024", "48"],
       ["Early stopping", "val mAUROC, patience 5", "val mAUROC, patience 8", "best val epoch"],
       ["Regularisation", "dropout 0.1", "dropout 0.3", "crop 0.85–1, ±7° rotation"],
       ["Seeds", "0, 1, 2", "0", "0"]],
      [1.4, 1.75, 1.6, 1.75])

# =================================================================================================
h1("5  Results")
h2("5.1  Main results on NIH ChestX-ray14")
text(T("main") + " summarises the main results on the official NIH test set. The LQA head on frozen RAD-DINO "
     "tokens reaches 0.826 [0.822, 0.830] with seed 0 and 0.827 ± 0.001 over three seeds, compared with 0.808 for "
     "end-to-end fine-tuning of DenseNet-121. The paired bootstrap difference is +0.018 (95% CI +0.015 to +0.021, "
     "p < 0.001). The same encoder with an MLP on the CLS token, the configuration of our first version, stays at "
     "0.801–0.802, 0.006 below fine-tuning (p = 0.002). The head therefore turns a frozen encoder that was weaker "
     "than fine-tuning into one that is clearly stronger, while training only 0.76 M parameters.")
table("main", "Mean AUROC on the NIH official test set (25,596 images). CI: 95% bootstrap; ±: standard deviation "
      "over three seeds. Our method in bold.",
      ["Method", "Encoder", "Trained part", "mAUROC", "95% CI / ± std"],
      [["CheXpert DenseNet + MLP (full+crop)", "frozen", "head", "0.711", "0.705–0.716"],
       ["ImageNet DenseNet + MLP (crop)", "frozen", "head", "0.747", "0.742–0.752"],
       ["BiomedCLIP + MLP (full+crop)", "frozen", "head", "0.756", "0.751–0.761"],
       ["RAD-DINO + MLP, CLS (full)", "frozen", "head", "0.801", "0.797–0.806"],
       ["RAD-DINO + MLP, CLS (full+crop)", "frozen", "head", "0.802", "0.797–0.807"],
       ["RAD-DINO + MLP, CLS + mean patch", "frozen", "head", "0.815", "0.811–0.819"],
       ["DenseNet-121 fine-tuned (crop)", "trained", "all", "0.807", "0.803–0.811"],
       ["DenseNet-121 fine-tuned (full)", "trained", "all", "0.808", "0.804–0.812"],
       ["CheXFound + LQA head", "frozen", "head", "0.818", "± 0.001"],
       ["RAD-DINO + LQA head", "frozen", "head", "0.827", "± 0.001"],
       ["Ensemble: RAD-DINO LQA + fine-tune", "—", "—", "0.834", "± 0.001"],
       ["Ensemble: RAD-DINO LQA + CheXFound LQA", "frozen", "heads", "0.834", "± 0.001"]],
      [2.75, 0.75, 0.9, 0.75, 1.1], bold_rows=(9, 10, 11))
text(F("nih_label") + " breaks the comparison down by finding. The LQA head improves on fine-tuning for all 14 "
     "findings. The largest gains are on Emphysema (0.941 vs. 0.898), Pneumothorax (0.889 vs. 0.849), Pleural "
     "thickening (0.807 vs. 0.781) and Hernia (0.926 vs. 0.908) — findings that were the weak points of the "
     "CLS-token head in our first version, where it trailed fine-tuning on Emphysema by 0.034 and on Hernia by "
     "0.037.")
figure("nih_label", "fig_per_label_v2.png", 4.6,
       "Per-finding AUROC on the NIH test set for fine-tuning, CheXFound + LQA and RAD-DINO + LQA (seed 0), "
       "sorted by our result. Our head is above fine-tuning on every finding.")
h2("5.2  Comparison with published results")
text(T("published") + " places the results among published numbers on the same official split; numbers obtained "
     "on random splits, such as CheXNet's 0.841 " + c("chexnet") + ", are excluded because they are not "
     "comparable. With a frozen encoder and a 0.76 M-parameter head, our model (0.827) is above all published CNN "
     "results on this split, including DualCheXNet " + c("dualchexnet") + " (0.823), which trains two networks, "
     "and on par with fully fine-tuned X-ray foundation models — 0.828 for EVA-X-S in an independent re-run " +
     c("seela") + ". It remains below the largest fine-tuned foundation model, EVA-X-B " + c("evax") + " (0.835). "
     "We therefore do not claim state-of-the-art accuracy; the contribution is reaching this level without "
     "fine-tuning the encoder.")
table("published", "Published mean AUROC on the official ChestX-ray14 test split. Our method in bold.",
      ["Method", "Training", "mAUROC"],
      [["Wang et al. " + c("wang"), "fine-tuned", "0.745"],
       ["Baltruschat et al., ResNet-38 " + c("baltruschat"), "fine-tuned", "0.806"],
       ["Guendel et al., DNet " + c("guendel"), "fine-tuned", "0.807"],
       ["DenseNet-121 (our baseline; also " + c("seela") + ")", "fine-tuned", "0.808"],
       ["SwinCheX " + c("swinchex"), "fine-tuned", "0.810"],
       ["SDFN " + c("sdfn"), "fine-tuned", "0.815"],
       ["Medical MAE, ViT-S " + c("mae"), "fine-tuned", "0.823"],
       ["DualCheXNet " + c("dualchexnet"), "fine-tuned", "0.823"],
       ["RAD-DINO + LQA", "head only", "0.827"],
       ["EVA-X-S, re-run " + c("seela"), "fine-tuned", "0.828"],
       ["EVA-X-B " + c("evax") + " ‡", "fine-tuned", "0.835"]],
      [2.9, 1.1, 0.9], bold_rows=(8,),
      note="‡ The EVA-X paper describes a 75k/11k/25k split; we could not confirm that it is exactly test_list.txt.")
h2("5.3  External validation on VinDr-CXR")
text("All models trained on NIH were applied to VinDr-CXR without any retraining or recalibration (" + T("vindr") +
     " and " + F("results") + "b). On the nine shared findings, the RAD-DINO LQA head reaches 0.906 ± 0.003, "
     "compared with 0.873 for fine-tuning; the paired bootstrap difference is +0.031 (95% CI +0.024 to +0.039, "
     "p < 0.001). The gap is larger than on NIH, where the same nine findings give 0.813 vs. 0.794 (+0.019). For "
     "comparison, the CLS-token MLP head of our first version was not distinguishable from fine-tuning on VinDr-CXR "
     "(−0.005, p = 0.20). Absolute AUROC values are about 0.08–0.09 higher on VinDr-CXR than on NIH for every "
     "model; we attribute this mainly to the cleaner radiologist labels rather than to better models, so models "
     "should be compared within a column.")
table("vindr", "Mean AUROC on the 9 findings shared by NIH and VinDr-CXR (trained on NIH only; ±: std over 3 "
      "seeds). Our method in bold.",
      ["Method", "NIH test (9)", "VinDr-CXR (9)"],
      [["DenseNet-121 fine-tuned (full)", "0.794", "0.873"],
       ["DenseNet-121 fine-tuned (crop)", "0.793", "0.878"],
       ["RAD-DINO + MLP (CLS, full+crop)", "0.795", "0.878"],
       ["CheXFound + LQA", "0.803", "0.890 ± 0.006"],
       ["RAD-DINO + LQA", "0.813", "0.906 ± 0.003"],
       ["Ensemble: RAD-DINO LQA + fine-tune", "0.819", "0.914 ± 0.003"],
       ["Ensemble: RAD-DINO LQA + CheXFound LQA", "0.820", "0.915 ± 0.002"]],
      [3.0, 1.1, 1.3], bold_rows=(4, 5, 6))
figure("results", "fig_results_v2.png", 6.5,
       "Main results at a glance. (a) NIH official test mAUROC of every model family with 95% bootstrap CI (seed "
       "std for the LQA heads); dashed line: fine-tuning. (b) The same models on the 9 findings shared with "
       "VinDr-CXR, NIH (open) versus VinDr-CXR (filled), trained on NIH only. (c) Head ablation on identical tokens "
       "for two frozen encoders.")
text("Per finding (" + F("vindr_label") + "), the LQA head improves on fine-tuning for seven of the nine VinDr-CXR "
     "classes, most clearly for Atelectasis (0.884 vs. 0.783), Pneumothorax (0.970 vs. 0.896) and Pulmonary "
     "fibrosis (0.849 vs. 0.799); fine-tuning remains better for Pleural effusion (0.961 vs. 0.945) and "
     "Consolidation (0.958 vs. 0.949). Atelectasis and Pneumothorax have only 62 and 58 positives, so their "
     "estimates are the least precise. CheXFound + LQA is better than our RAD-DINO head on Cardiomegaly and "
     "Pleural thickening but much weaker on Infiltration and Nodule/Mass.")
figure("vindr_label", "arxiv/fig_vindr_label.png", 5.2,
       "Per-finding AUROC on VinDr-CXR for models trained only on NIH; n+ is the number of positive images. "
       "Our RAD-DINO + LQA head (diamonds) is best or close to best on seven of the nine findings.")
h2("5.4  Stability across seeds and agreement between models")
text(F("seeds") + " shows every seed. RAD-DINO + LQA varies by at most 0.0024 between seeds on NIH (0.826–0.828) "
     "and by 0.006 on VinDr-CXR (0.904–0.910), whereas its margin over fine-tuning is +0.018 and +0.031; the "
     "advantage is therefore not the result of a lucky seed. CheXFound + LQA varies more on VinDr-CXR "
     "(0.883–0.894).")
figure("seeds", "arxiv/fig_seeds.png", 6.3,
       "Seed-to-seed stability. Each marker is one seed (0, 1, 2); bars show mean ± std. The dashed line is "
       "fine-tuned DenseNet-121. (a) NIH official test, 14 findings. (b) VinDr-CXR, 9 findings, without retraining.")
text(F("agreement") + " measures how similarly the models rank the test images: the Spearman correlation of their "
     "scores, averaged over the 14 findings. The three RAD-DINO heads agree strongly with one another "
     "(ρ = 0.81–0.88), whereas our LQA head agrees much less with fine-tuned DenseNet-121 (0.71) and with "
     "CheXFound + LQA (0.76). Models that rank images differently make partly independent errors, which explains "
     "why averaging them helps: relative to RAD-DINO + LQA alone, the ensemble with fine-tuning gains +0.007 on NIH "
     "and +0.008 on VinDr-CXR, and the ensemble with CheXFound + LQA gains +0.007 and +0.009.")
figure("agreement", "arxiv/fig_agreement.png", 3.9,
       "Agreement between models on the NIH test set: Spearman correlation of the predicted scores, averaged over "
       "the 14 findings. Lower agreement means more complementary errors and larger ensemble gains.")
h2("5.5  Ablation studies")
h3("Effect of the head design.")
text(T("head") + " and " + F("results") + "c isolate the head on the same token cache. Adding the mean of the patch "
     "tokens to the CLS token already improves mAUROC by +0.014, showing that the patch tokens contain information "
     "that the CLS token does not. Replacing the mean by label-specific attention adds a further +0.011, and the "
     "total gain over the CLS-token head is +0.025. On CheXFound the same comparison gives +0.027 on NIH and +0.086 "
     "on VinDr-CXR, so the benefit of attending to patch tokens is not specific to one encoder.")
table("head", "Head ablation on frozen RAD-DINO tokens (NIH test, seed 0; paired bootstrap, A − B). Rows with our "
      "LQA head in bold.",
      ["A vs. B", "Δ mAUROC", "95% CI", "p"],
      [["CLS + mean patch vs. CLS", "+0.014", "0.011 to 0.016", "< 0.001"],
       ["LQA vs. CLS + mean patch", "+0.011", "0.009 to 0.013", "< 0.001"],
       ["LQA vs. CLS", "+0.025", "0.022 to 0.027", "< 0.001"],
       ["LQA vs. fine-tuning", "+0.018", "0.015 to 0.021", "< 0.001"]],
      [2.4, 0.9, 1.3, 0.8], bold_rows=(1, 2, 3))
h3("Effect of lung cropping.")
text("Cropping significantly improves only the generic ImageNet encoder (+0.021 with a linear head, +0.010 with an "
     "MLP head, p < 0.001; " + T("crop") + " and " + F("crop") + "). For RAD-DINO the effect is zero (p = 0.44) and "
     "fine-tuning does not benefit either (p = 0.56). The cosine similarity explains why: the median similarity "
     "between the full-image and crop embeddings of the same image is 0.994 for RAD-DINO, compared with 0.933 for "
     "the CheXpert DenseNet, 0.833 for BiomedCLIP and 0.714 for ImageNet, consistent with DINO training that makes "
     "the CLS token invariant across crops of one image. We therefore build the token cache from full images only, "
     "which also removes the segmentation step from the pipeline.")
table("crop", "Effect of lung cropping (NIH test; paired bootstrap, A − B).", ["Comparison", "Δ", "95% CI", "p"],
      [["ImageNet linear: crop − full", "+0.021", "0.016 to 0.027", "< 0.001"],
       ["ImageNet MLP: crop − full", "+0.010", "0.006 to 0.014", "< 0.001"],
       ["RAD-DINO MLP: crop − full", "−0.000", "−0.001 to 0.000", "0.44"],
       ["Fine-tune: crop − full", "−0.001", "−0.004 to 0.002", "0.56"],
       ["RAD-DINO linear: full+crop − full", "+0.017", "0.013 to 0.022", "< 0.001"],
       ["RAD-DINO MLP: full+crop − full", "+0.001", "−0.001 to 0.003", "0.50"]],
      [2.5, 0.8, 1.4, 0.8])
figure("crop", "fig_crop_effect.png", 6.0,
       "Mean AUROC with full images (rings) and lung crops (dots) for each frozen encoder and head, with the "
       "crop − full difference. Cropping helps the ImageNet encoder but not RAD-DINO.")
h3("Effect of the encoder.")
text("Among the CLS-token encoders, RAD-DINO is clearly the strongest (0.802 vs. at most 0.756; +0.046 over "
     "BiomedCLIP, p < 0.001), and the CheXpert-supervised DenseNet is the weakest (0.711): the last-layer features "
     "of a supervised model are compressed towards its training labels rather than forming a general "
     "representation. To test whether the LQA result depends on RAD-DINO, we trained the identical head on "
     "CheXFound tokens (" + T("encoder") + "). CheXFound is weaker than RAD-DINO at every head — by 0.011–0.012 with "
     "MLP heads and by 0.008 with the LQA head on NIH (95% CI −0.011 to −0.006, p < 0.001), and by 0.021 on "
     "VinDr-CXR (p < 0.001) — despite being a larger model. CheXFound + LQA still outperforms fine-tuning on both "
     "NIH (+0.010, p < 0.001) and VinDr-CXR (+0.010, p = 0.014).")
table("encoder", "The same heads on two frozen encoders (NIH test unless stated; LQA: mean ± std over 3 seeds). "
      "Our main configuration in bold.",
      ["Head", "RAD-DINO", "CheXFound"],
      [["MLP on CLS", "0.801", "0.790"],
       ["MLP on CLS + mean patch", "0.815", "0.803"],
       ["LQA head", "**0.827 ± 0.001", "0.818 ± 0.001"],
       ["LQA head, VinDr-CXR (9)", "**0.906 ± 0.003", "0.890 ± 0.006"],
       ["Backbone", "ViT-B/14", "ViT-L/16"]],
      [2.2, 1.4, 1.4])
text("Two caveats apply. We use only CheXFound's last layer, whereas its GLoRI head draws on the last four layers " +
     c("chexfound") + ", and the 32×32 → 8×8 pooling compresses CheXFound's finer grid more than RAD-DINO's 37×37 "
     "grid. The comparison is therefore between the two encoders inside our pipeline, not a statement about "
     "CheXFound with its own head. The two encoders are nevertheless complementary (" + F("agreement") + "): their "
     "validation-weighted ensemble improves on CheXFound alone by +0.016 on NIH and +0.029 on VinDr-CXR (both "
     "p < 0.001), reaching 0.834 and 0.915 without any fine-tuning.")
h2("5.6  Qualitative analysis of attention maps")
text(F("attn14") + " shows all 14 queries of the trained RAD-DINO head on two NIH test images, each map averaged "
     "over the eight heads and upsampled from the 8×8 grid. Different queries attend to different regions of the "
     "same image, so the head does not collapse to one global summary. In (a), labelled Nodule, the Nodule query "
     "(p = 0.58) concentrates on the left mid zone and the hilum. The Effusion query also gives a high score "
     "(p = 0.83) and attends to the left costophrenic angle; because NIH labels are mined from reports, we cannot "
     "tell whether this is a false positive or a finding missing from the label. In (b), labelled Atelectasis and "
     "Effusion, both labelled queries (p = 0.56 and 0.53) attend to the right lower zone and costophrenic angle.")
figure("attn14", "arxiv/fig_attn14.png", 6.5,
       "All 14 label queries of our RAD-DINO LQA head on two NIH test images. Orange frames mark the findings in "
       "the image's NIH label; p is the predicted probability. Maps are averaged over the eight attention heads "
       "and upsampled from the 8×8 token grid.")
text(F("attn_top") + " shows, for four findings, the positive test image on which the head is most confident. The "
     "Cardiomegaly query attends to the cardiac silhouette and the borders of the heart, the Effusion query to the "
     "lower lateral chest wall and costophrenic angle, and the Mass query to the hilar regions. The maps are coarse "
     "(each cell covers 1/64 of the image) and show where the head pooled features from; they are not a "
     "segmentation of the lesion.")
figure("attn_top", "../../results/attn/attn_maps.png", 5.6,
       "Attention of the Cardiomegaly, Effusion, Pneumothorax and Mass queries of our RAD-DINO LQA head on the test "
       "image with the highest predicted probability for each finding (top: input; bottom: attention averaged over "
       "heads).")
text("The maps also expose a known failure mode. On the most confident Pneumothorax image of the CheXFound head (" +
     F("shortcut") + "), the Pneumothorax query attends to a chest drain rather than to the pleural line. Chest "
     "drains are placed to treat pneumothorax, so in NIH they are strongly correlated with the label, and models "
     "are known to use them as a shortcut " + c("oakden") + ". The attention maps make such behaviour visible, "
     "which a CLS-token classifier does not.")
figure("shortcut", "fig_shortcut_ptx.png", 1.45,
       "A shortcut: the Pneumothorax query of the CheXFound LQA head attends to a chest drain (bottom) rather than "
       "to the pleural line.")

# =================================================================================================
h1("6  Discussion")
h2("6.1  Why the label-query head works")
text("The results support the view that the main limitation of frozen encoders in our first version was the "
     "readout, not the features. The CLS token is trained to be invariant to crops and therefore summarises the "
     "global appearance of the radiograph; information about where an abnormality lies — and whether it exists "
     "when it is small — is weakened. Patch tokens retain this information, as the +0.014 gain of simple mean "
     "pooling shows, and label queries let each finding select the regions relevant to it (" + F("attn14") + "). "
     "The largest per-finding gains on NIH are for Emphysema, Pneumothorax and Pleural thickening, which depend on "
     "local texture or on the periphery of the lungs, in line with the small-lesion analysis of Muthyala et al. " +
     c("smallsig") + " and the attention-pooling results of Gupta et al. " + c("gupta") + " on MIMIC-CXR.")
h2("6.2  Generalisation and clinical implications")
text("The advantage of the frozen encoder grows on external data (+0.018 on NIH, +0.031 on VinDr-CXR). A plausible "
     "explanation is that a fine-tuned network adapts all of its weights to the NIH acquisition conditions and to "
     "its noisy labels, whereas a frozen encoder pretrained on several hospitals keeps representations that "
     "transfer, and only 0.76 M parameters are fitted to NIH. For clinical use the framework has two practical "
     "properties: a new label set or a new site requires retraining only the head, not the encoder, and every "
     "prediction comes with a per-finding attention map that can reveal shortcuts such as chest drains before "
     "deployment.")
h2("6.3  Limitations and future work")
bullets(["NIH labels are mined from reports and are noisy, which limits the measurable AUROC; VinDr-CXR covers only "
         "9 of the 14 findings and two classes have fewer than 70 positives.",
         "RAD-DINO and CheXFound saw NIH images (without labels) during self-supervised pretraining, and the PSPNet "
         "was trained on a subset of NIH images; no encoder used NIH labels, but a domain advantage is possible.",
         "The LQA head's hyper-parameters were not tuned, and CheXFound was used with its last layer only.",
         "Attention maps are coarse (8×8) and qualitative; they were not evaluated against lesion annotations.",
         "Fine-tuning was run with one seed and without extensive tuning.",
         "Future work: multi-layer tokens, a finer token grid, DeLong tests, calibration on the external site, and "
         "quantitative evaluation of the attention maps with VinDr-CXR bounding boxes."])

h1("7  Conclusion")
text("We presented Crop-then-Embed, a two-stage framework for multi-label chest X-ray classification that runs a "
     "frozen foundation model once to cache patch-level tokens and trains only a label-query attention head. On "
     "the official NIH ChestX-ray14 split the head reaches a mean AUROC of 0.827 ± 0.001, outperforming end-to-end "
     "DenseNet-121 fine-tuning on all 14 findings while training only 0.76 M parameters, and the advantage widens "
     "to +0.031 on external VinDr-CXR data. Ablations show that the gain comes from reading the patch tokens rather "
     "than from lung cropping, that it holds for a second encoder, and that RAD-DINO is the stronger of the two "
     "encoders in this setting. Frozen X-ray foundation models with a suitable readout are a practical and "
     "transparent alternative to end-to-end fine-tuning.")

h1("References")
for i, (_, r) in enumerate(REFS, 1):
    p = para([f"[{i}]\t{r}"], WD_ALIGN_PARAGRAPH.LEFT, 9, after=3)
    p.paragraph_format.left_indent = Inches(0.35)
    p.paragraph_format.first_line_indent = Inches(-0.35)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(0.35))

assert figure.n == len(FIGS) and table.n == len(TABS)
doc.save(OUT)
print("wrote", OUT, "| figures", figure.n, "| tables", table.n, "| equations", len(EQ))
