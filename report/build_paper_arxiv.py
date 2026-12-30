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
DATE = "December 30, 2026"
TEXT_W = 6.5
FONT = "Times New Roman"

import sys  # noqa: E402
sys.path.insert(0, HERE)
from paper_common import ADVISOR_MAIL, ADVISOR_NAME, REFS  # noqa: E402

REF_N = {k: i + 1 for i, (k, _) in enumerate(REFS)}


def c(*keys):
    return "[" + ", ".join(str(REF_N[k]) for k in keys) + "]"


FIGS = ["overview", "head", "data", "protocol", "nih_label", "results", "vindr_label", "seeds", "agreement",
        "crop", "attn14", "detection", "attn_top", "shortcut"]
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
        r = p.add_run(f"A Preprint, {DATE}")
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
para([(ADVISOR_NAME + "*", {"bold": True}), ", " + ", ".join(AFFIL) + ". *Corresponding author"
      + (f": {ADVISOR_MAIL}" if ADVISOR_MAIL else "")], WD_ALIGN_PARAGRAPH.CENTER, 9.5,
     before=8, after=10)

para([("Abstract", {"bold": True})], WD_ALIGN_PARAGRAPH.CENTER, 12, before=4, after=6, keep=True)
para(["Most multi-label chest X-ray classifiers fine-tune a whole convolutional network and describe each radiograph "
      "with a single global feature vector. We study a lighter alternative called Crop-then-Embed. A frozen "
      "self-supervised encoder, RAD-DINO, processes every image once, and we keep its CLS token together with an 8×8 "
      "grid of pooled patch tokens. The only trained part is a label-query attention (LQA) head with 0.76 M "
      "parameters, in which each of the 14 findings has its own learned query that gathers evidence from the patch "
      "tokens. On the official NIH ChestX-ray14 test split the head reaches a mean AUROC of 0.827 ± 0.001 over three "
      "seeds, while an end-to-end fine-tuned DenseNet-121 reaches 0.808 (paired bootstrap p < 0.001), and the head is "
      "better on all 14 findings. We then apply the same models, without retraining, to VinDr-CXR images from Vietnam "
      "that were labelled by radiologists. The scores are 0.906 and 0.873, so the gap widens outside the training "
      "hospital. With the same head, the larger CheXFound encoder reaches 0.818, and a validation-weighted ensemble "
      "of the two frozen encoders reaches 0.834 on NIH and 0.915 on VinDr-CXR. The attention maps of the queries often "
      "point to plausible regions, and they also exposed one case in which the pneumothorax query relied on a chest "
      "drain."], size=10, indent=0.5, after=6)
para([("Keywords ", {"bold": True}), "Chest X-ray · Foundation models · RAD-DINO · Attention pooling · "
      "Multi-label classification · External validation"], WD_ALIGN_PARAGRAPH.LEFT, 10, after=8, indent=0.5)

# =================================================================================================
h1("1  Introduction")
text("The chest radiograph is one of the most common imaging examinations, and it is also easy to misread: a review of "
     "missed lung cancer reports that about 90% of these diagnostic errors occur on chest radiographs " + c("delciello") +
     ". This has made automated reading an active topic, and since its release NIH ChestX-ray14 " + c("wang") +
     " has been the usual benchmark for classifying 14 thoracic findings at once. Most methods follow CheXNet " +
     c("chexnet") + " and fine-tune a convolutional network pretrained on ImageNet " + c("imagenet") + " end-to-end. On "
     "the official test split, methods of this kind have moved from a mean AUROC of 0.745 " + c("wang") + " to values "
     "between 0.807 and 0.823 " + c("guendel", "sdfn", "dualchexnet", "swinchex") + ".")
text("We see two practical problems with this approach. The first is that any change to the preprocessing, the head or "
     "the loss means training the whole network again, so design choices are hard to compare one at a time. The second "
     "is that the network ends in global average pooling. Everything the classifier knows about the image is then one "
     "vector, although a nodule, a small pneumothorax or a blunted costophrenic angle covers only a small part of the "
     "radiograph.")
text("Self-supervised foundation models for chest radiographs, such as RAD-DINO " + c("raddino") + " and CheXFound " +
     c("chexfound") + ", make a different workflow possible. The encoder is left untouched and only a small classifier "
     "is trained on its output, an idea that already worked for earlier chest X-ray embeddings " + c("sellergren") +
     ". What the classifier reads matters, however. Many pipelines use only the global CLS token, and a recent study "
     "found that linear probes on this token can lose almost all of the signal of small lesions, while the patch tokens "
     "of the same encoder keep it " + c("smallsig") + ".")
text("Few studies have tested a frozen foundation model on the official ChestX-ray14 split with a head that reads the "
     "patch tokens. The authors of CheXFound proposed such a head (GLoRI), but they report results on CXR-LT " +
     c("cxrlt") + " and CheXpert " + c("chexpert") + " and not on ChestX-ray14 " + c("chexfound") + ". Attention pooling "
     "on a frozen RAD-DINO has been studied on MIMIC-CXR " + c("mimic", "gupta") + ". Our own first attempt used a "
     "frozen RAD-DINO with an MLP on the CLS token. It reached 0.802, significantly below fine-tuning (0.808). Cropping "
     "the images to the lungs, a common way to focus a model on the relevant region, did not close the gap, because the "
     "CLS token of RAD-DINO hardly changes when the image is cropped.")
text("This result led us to change what the head reads and to leave the encoder as it is. The resulting framework, "
     "Crop-then-Embed, is shown in " + F("overview") + ". The paper makes three contributions:")
bullets([[("Reusable token cache. ", {"bold": True}),
          "RAD-DINO is run once per dataset. For each image we store the CLS token and an 8×8 grid of average-pooled "
          "patch tokens as a 65×768 array in half precision. All later experiments read this cache, so a head can be "
          "trained again with another seed, setting or label set without running the encoder."],
         [("Label-query attention head. ", {"bold": True}),
          "We adapt query-based multi-label decoders " + c("mldecoder", "q2l") + " to cached tokens. Each finding has a "
          "learned query that cross-attends to the 64 patch tokens, followed by a feed-forward block and its own "
          "classifier, and a linear path from the CLS token is added to the score. The head has 0.76 M parameters and "
          "gives one attention map per finding."],
         [("Strict and reproducible evaluation. ", {"bold": True}),
          "We use the official NIH test split, a validation set separated by patient, three seeds, bootstrap confidence "
          "intervals and paired bootstrap tests. The models trained on NIH are applied unchanged to VinDr-CXR " +
          c("vindr") + ", and the same head is also trained on CheXFound tokens to check whether the result depends on "
          "the encoder."]])
figure("overview", "diagrams/fig1_overview_v2.png", 6.5,
       "Overview of Crop-then-Embed. Stage I (frozen, run once per dataset) optionally crops the lungs, encodes the "
       "image with RAD-DINO and caches the CLS token together with 8×8 pooled patch tokens. Stage II (the only "
       "trained part) is the label-query attention head: 14 learned queries cross-attend to the patch tokens and "
       "are combined with a linear skip from the CLS token to give one probability per finding.")

text("The rest of the paper is organised as follows. Section 2 reviews related work. Section 3 describes the token cache "
     "and the label-query attention head. Section 4 introduces the datasets, the research questions, the compared models "
     "and the evaluation protocol. Section 5 answers the questions one by one, Section 6 discusses the findings and "
     "their limits, and Section 7 concludes.")

# =================================================================================================
h1("2  Related Work")
text("Crop-then-Embed builds on four lines of work: supervised classifiers trained end-to-end on ChestX-ray14 "
     "(Section 2.1), self-supervised foundation models for chest radiographs (Section 2.2), query-based "
     "classification heads that read spatial features (Section 2.3), and studies of lung cropping, generalisation "
     "and shortcut learning (Section 2.4). Section 2.5 positions our study among them (" + T("related") + ").")
h2("2.1  Chest X-ray classification on ChestX-ray14")
text("Wang et al. " + c("wang") + " released ChestX-ray14 with labels mined from radiology reports and an official "
     "test split by patient. Their ImageNet ResNet-50 reached a mean AUROC of 0.745. CheXNet " + c("chexnet") +
     " fine-tuned a DenseNet-121 " + c("densenet") + " and reported 0.841, but on a random split, so the number cannot be "
     "compared with results on the official one. Several later papers did use the official split. Baltruschat et al. " +
     c("baltruschat") + " compared architectures and the use of patient metadata, with 0.806 for a ResNet-38. Guendel et "
     "al. " + c("guendel") + " trained a DenseNet-121 on full-resolution images (0.807). SDFN " + c("sdfn") + " fuses "
     "features of the whole image and of a segmented lung crop (0.815), and DualCheXNet " + c("dualchexnet") + " fuses two "
     "asymmetric networks (0.823). SwinCheX " + c("swinchex") + " uses a Swin transformer in place of the CNN (0.810), "
     "and Xiao et al. " + c("mae") + " reached 0.823 with a ViT-S pretrained on chest radiographs as a masked "
     "autoencoder. A recent benchmark " + c("seela") + " trained such models again under one protocol. It obtained 0.808 "
     "for DenseNet-121, which is exactly the value of our fine-tuning baseline, and 0.828 for a fine-tuned EVA-X-S.")
text("The improvements in this line of work come from three sources: a stronger backbone, additional input such as a "
     "lung crop " + c("sdfn") + " or patient metadata " + c("baltruschat") + ", and better pretraining " +
     c("mae", "evax") + ". In every case the whole network is optimised on the NIH training set and has to be trained "
     "again for each new design. Two points should be kept in mind when the numbers are compared. The labels were "
     "extracted from reports by language processing and not assigned by radiologists looking at the images. A visual "
     "check of a sample found that many of them do not match the image " + c("noise") + ", which limits the AUROC that "
     "any model can reach. In addition, many papers use random splits of their own. We therefore compare only with "
     "numbers obtained on the official test_list.txt split (Section 5.2).")
h2("2.2  Foundation models for chest radiographs")
text("DINOv2 " + c("dinov2") + " learns image features without labels by self-distillation between views of the same "
     "image. RAD-DINO " + c("raddino") + " applies this method to chest radiographs with a ViT-B/14 " + c("vit") + ". Its "
     "five public training datasets include the NIH images, but not their labels, and the authors showed that "
     "pretraining on images alone can match or exceed encoders supervised with text. CheXFound " + c("chexfound") +
     " uses a larger ViT-L/16 at 512 px, and RayDINO " + c("raydino") + " also trains on radiographs in the style of "
     "DINOv2. EVA-X " + c("evax") + " combines masked image modelling with contrastive learning and reports 0.833 to "
     "0.835 on ChestX-ray14 after full fine-tuning. BiomedCLIP " + c("biomedclip") + " is a vision-language model "
     "trained on figures and captions from PubMed, and only a fraction of these figures are radiographs.")
text("Foundation models are usually evaluated in one of two ways. In linear probing the encoder is frozen and a linear "
     "classifier is fitted on a global embedding, which is either the CLS token or the average of the patch tokens " +
     c("dinov2") + ". In fine-tuning all weights are updated for the target task. Probing measures the quality of the "
     "representation but sees one vector per image. Fine-tuning usually gives the best accuracy but turns a general "
     "encoder into one that serves a single task. Our approach lies between the two. The encoder stays frozen, as in "
     "probing, but the head reads all patch tokens and can use the spatial information that a global probe never sees.")
h2("2.3  Query-based heads and attention pooling")
text("A classifier on a pooled feature or a CLS token sees the image as one vector. Query2Label " + c("q2l") + " and "
     "ML-Decoder " + c("mldecoder") + " take another route: each label has a learnable query that attends to the spatial "
     "feature map through a transformer decoder " + c("vaswani") + ", which improved multi-label benchmarks on natural "
     "images. For chest radiographs, the GLoRI head of CheXFound " + c("chexfound") + " combines label queries with a "
     "global token on a frozen encoder and gained 3.1 to 3.2 AUROC points over a linear probe on CXR-LT and CheXpert. "
     "Gupta et al. " + c("gupta") + " compared a linear head, an MLP and multi-layer attention pooling on a frozen "
     "RAD-DINO for MIMIC-CXR, and attention pooling was the best choice for every finding. Muthyala et al. " +
     c("smallsig") + " used controlled perturbations on five frozen foundation models. Their CLS-token probes were near "
     "chance on small lesions, whereas probes on the patch tokens were not.")
text("The query mechanism goes back to the object queries of DETR " + c("detr") + ", where a fixed set of learned vectors "
     "attends to an image feature map and each vector specialises in one output. In multi-label classification the "
     "outputs are the labels. The query of a label learns which features count as evidence for it, and its attention "
     "weights show where it looked. The extra cost over global pooling is one attention layer and the query vectors, and "
     "in return different labels can use different parts of the image. Query2Label and ML-Decoder train this head "
     "together with the backbone. We use a single decoder layer, add a linear path from the CLS token, and apply the "
     "head to cached tokens of an encoder that is never updated.")
h2("2.4  Lung cropping, generalisation and shortcuts")
text("Restricting the input to the lung field is a common preprocessing step: SDFN " + c("sdfn") + " uses a "
     "segmentation network to crop the lungs, and the TorchXRayVision library " + c("xrv") + " provides a PSPNet " +
     c("pspnet") + " trained on ChestX-Det " + c("chestdet") + " for anatomical segmentation. Chest X-ray models are "
     "known to generalise poorly across hospitals " + c("zech") + " and to exploit shortcuts such as laterality "
     "markers " + c("degrave") + " or chest drains for pneumothorax " + c("oakden") + ". VinDr-CXR " + c("vindr") +
     " provides radiologist-labelled images from two Vietnamese hospitals and is therefore a useful external test "
     "for models trained on NIH data.")
text("Shortcuts are hard to detect from accuracy alone, because a shortcut that is present in both the training and the "
     "test data raises the test score. Showing where a model looks is one way to find them, and class activation maps " +
     c("cam") + " are a well-known example. A head that pools features through per-label attention produces such a map as "
     "part of its forward pass, without a separate method. We use it in Section 5.6.")
h2("2.5  Positioning of this work")
text(T("related") + " compares the closest methods on four points: how the encoder is trained for the target task, how the "
     "classifier reads its features, whether results are reported on the official ChestX-ray14 split, and whether there "
     "is an external test. Fine-tuned CNNs and transformers report results on the official split, but they train the "
     "whole network and read a single global vector. The GLoRI head of CheXFound and the attention pooling of Gupta et "
     "al. read the patch tokens of a frozen encoder, but they were evaluated on other datasets. To our knowledge, a "
     "frozen foundation encoder with a label-query head has not yet been evaluated on the official ChestX-ray14 split "
     "together with an external test, and this is the gap that our study addresses.")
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
text("The design rests on two assumptions. The first is that a foundation model pretrained on a large and diverse "
     "collection of radiographs already produces features that separate the findings, so the remaining task is to read "
     "them in the right places. The second is that the right place differs between findings. For Cardiomegaly it is the "
     "heart, for Effusion the costophrenic angles, and for Pneumothorax the lung periphery, so one global summary is not "
     "enough. The token cache follows from the first assumption and the label queries from the second.")
h2("3.2  Lung crop (optional)")
text("A PSPNet " + c("pspnet") + " from TorchXRayVision " + c("xrv") + ", trained on ChestX-Det " + c("chestdet") +
     ", segments 14 anatomical structures at 512×512 pixels. We take the union of the left and right lung channels, "
     "thresholded at 0.5, as the lung mask. Its bounding box is enlarged by 8% on each side, mapped back to the original "
     "resolution and padded to a square. A box that covers less than 15% of the image signals a failed segmentation, and "
     "the full image is used instead. This happened for 320 of the 112,120 NIH images (0.29%) and for none of the "
     "VinDr-CXR images. On average the box keeps 65% of the image area.")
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
text("in half precision. Row 0 is the CLS token, and rows 1 to 64 follow the 8×8 grid row by row from the top left to the "
     "bottom right of the image, so each pooled token summarises a fixed 1/64 region of the radiograph. "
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
text("The token matrix $\\mathbf{T}$ holds one global token and 64 regional tokens, but it does not say which regions "
     "matter for which finding. The label-query attention head (" + F("head") + ") learns this choice. It receives "
     "$\\mathbf{T}$ and returns one logit for each of the $C = 14$ findings in three steps: the patch tokens are "
     "prepared as keys and values, every finding gathers its own evidence from them, and this evidence is turned into "
     "a score.")
text("In the first step, all tokens are layer-normalised and split into the CLS token $\\tilde{\\mathbf{c}}$ and the "
     "64 patch tokens $\\tilde{\\mathbf{P}} \\in \\mathbb{R}^{64 \\times 768}$. The patch tokens are projected to the "
     "smaller head width $d = 256$, and learned position embeddings $\\mathbf{E}_h$ are added so that the head knows "
     "where in the image each token comes from. The result serves as both keys and values:")
eq(r"\mathbf{K} = \mathbf{V} = \tilde{\mathbf{P}}\mathbf{W}_p + \mathbf{b}_p + \mathbf{E}_h", "proj")
text("where $\\mathbf{W}_p \\in \\mathbb{R}^{768 \\times 256}$ and $\\mathbf{b}_p$ are the weights and the bias of the "
     "projection and $\\mathbf{E}_h \\in \\mathbb{R}^{64 \\times 256}$.")
text("In the second step, the findings enter the computation. Each finding $c$ owns a learned query $\\mathbf{q}_c \\in "
     "\\mathbb{R}^{256}$, and the 14 queries are stacked in $\\mathbf{Q} \\in \\mathbb{R}^{14 \\times 256}$. "
     "Multi-head cross-attention " + c("vaswani") + " with $H = 8$ heads of width $d_k = 32$ compares every query with "
     "every key and then averages the values with the resulting weights:")
eq(r"\mathbf{A}_h = \mathrm{softmax}\left(\frac{\mathbf{Q}\mathbf{W}_h^{Q}\left(\mathbf{K}\mathbf{W}_h^{K}"
   r"\right)^{\top}}{\sqrt{d_k}}\right)", "attn")
eq(r"\mathbf{O} = \left[\mathbf{A}_1\mathbf{V}\mathbf{W}_1^{V};\, \dots;\, \mathbf{A}_H\mathbf{V}"
   r"\mathbf{W}_H^{V}\right]\mathbf{W}^{O}", "mha")
text("where $\\mathbf{W}_h^{Q}$, $\\mathbf{W}_h^{K}$ and $\\mathbf{W}_h^{V}$ are the projections of head $h$ and "
     "$\\mathbf{W}^{O}$ merges the heads. Row $c$ of $\\mathbf{A}_h \\in \\mathbb{R}^{14 \\times 64}$ shows how finding "
     "$c$ distributes its attention over the 64 patches. Averaged over the heads and reshaped to 8×8, this row is the "
     "attention map shown in Section 5.6, so the maps are a by-product of the prediction and need no additional method. "
     "The gathered features $\\mathbf{O}$ are then refined by a residual connection with layer normalisation and by a "
     "feed-forward block (256 → 512 → 256, GELU):")
eq(r"\mathbf{H} = \mathrm{LN}(\mathbf{Q} + \mathbf{O}), \quad \mathbf{H}' = \mathbf{H} + "
   r"\mathrm{FFN}(\mathbf{H})", "ffn")
text("In the third step, the evidence becomes a score. Row $c$ of $\\mathbf{H}'$, written $\\mathbf{h}'_c$, is the final "
     "description of finding $c$ and is read by a linear classifier that belongs to this finding only. Some findings, "
     "such as an enlarged heart, concern the whole thorax and not a single region, so a linear skip path from the CLS "
     "token adds a global estimate:")
eq(r"s_c = \mathbf{w}_c^{\top}\mathbf{h}'_c + b_c + \left(\mathbf{W}_s\tilde{\mathbf{c}} + "
   r"\mathbf{b}_s\right)_c", "logit")
text("and the predicted probability is $p_c = \\sigma(s_c)$. In this way the queries contribute the local evidence and the "
     "CLS token contributes the global view. For regularisation, dropout of 0.1 is applied to the attention weights, "
     "after the attention output, inside the feed-forward block and on the CLS token of the skip path.")
text("The head also has a simple interpretation. A query can be read as a learned description of what the evidence for its "
     "finding looks like in the feature space of the encoder. Its scaled dot product with the 64 keys measures how well each region fits this description, the "
     "softmax turns the scores into weights that sum to one, and the weighted average of the values is the pooled "
     "representation of the finding. Mean pooling of the patch tokens is the special case in which every weight equals "
     "1/64, and an MLP on the CLS token ignores the patch tokens completely. The head therefore covers both baselines of "
     "Section 3.6 as simpler cases, and this is what the ablation in Section 5.5 "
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
text("One radiograph can show several findings at once, so the 14 probabilities of the head do not compete with each other. "
     "We therefore train it with binary cross-entropy, which treats every finding as a separate yes or no question. All "
     "other heads and the fine-tuned network use the same loss, so a difference between two models cannot come from the "
     "objective:")
eq(r"\mathcal{L} = -\frac{1}{NC}\sum_{i,c}\left[y_{ic}\log p_{ic} + \bar{y}_{ic}\log\bar{p}_{ic}\right]", "bce")
text("where $y_{ic} \\in \\{0, 1\\}$ is the label of finding $c$ for image $i$, $\\bar{y}_{ic} = 1 - y_{ic}$, "
     "$\\bar{p}_{ic} = 1 - p_{ic}$ and $N$ is the mini-batch size. The findings are not weighted by their frequency, "
     "because the primary metric, AUROC, depends only on the ranking of the scores and is not affected by the label "
     "prevalence.")
text("Since the encoder is frozen, the gradient of this loss updates the head alone, and every mini-batch consists of "
     "cached tokens instead of images. The head is optimised with AdamW " + c("adamw") + " and a cosine learning-rate "
     "schedule, and the seed determines both the initial weights and the order of the images. The loss is minimised on "
     "the training set, but the final model is chosen by the metric that we report. After every epoch we compute the "
     "mean AUROC on the NIH validation set and keep the weights of the best epoch, and training stops when this value "
     "has not improved for five consecutive epochs (eight for the MLP heads). No test set is involved in this choice. "
     "The exact settings are listed in Section 4.5, and the heads described next are trained by the same procedure.")
h2("3.6  Baselines")
text("The baselines answer three questions in turn: whether the head matters, whether the encoder matters, and whether a "
     "frozen encoder can compete with fine-tuning. For the first question, two further heads are trained on the same "
     "token cache. One is an MLP on the CLS token, which sees only the global summary. The other is an MLP on the CLS "
     "token concatenated with the mean of the patch tokens, as in the linear evaluation of DINOv2 " + c("dinov2") + ", "
     "which sees all regions but gives them equal weight. The step from the first to the second shows what the patch "
     "tokens add, and the step from the second to the LQA head shows what label-specific attention adds. Both MLPs "
     "standardise their input with training-set statistics and use one hidden layer of 512 units with GELU and dropout "
     "0.3.")
text("For the second question, the MLP is applied to the image embeddings of three other frozen encoders: a DenseNet-121 "
     "trained on ImageNet (1024-d), the DenseNet-121 of TorchXRayVision trained on CheXpert (1024-d) and BiomedCLIP "
     "(512-d). The TorchXRayVision weights trained on NIH labels are excluded to avoid label leakage. Each encoder is "
     "tested on full images, on lung crops and on the concatenation of both, together with a linear head in the "
     "cropping experiments, so the same runs also show whether cropping helps. CheXFound, the encoder closest to "
     "RAD-DINO, is compared with all three token heads, including the LQA head (Section 5.5).")
text("The third question needs an end-to-end baseline, which is the usual approach on this dataset. As in CheXNet " +
     c("chexnet") + ", an ImageNet DenseNet-121 " + c("densenet") + " receives a 14-way output, and all of its 6.97 M "
     "parameters are fine-tuned. It is trained on 224×224 inputs with random resized crops (scale 0.85 to 1) and "
     "rotations of up to ±7°, using Adam " + c("adam") + " with a one-cycle schedule " + c("onecycle") + " for eight "
     "epochs. The data split, the loss and the selection by validation mAUROC are the same as for the heads, so the two "
     "approaches can be compared directly on the same test images. Finally, we average the probabilities of two models "
     "with a weight chosen on the validation set (Section 4.4) to test whether they complement each other.")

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
     "output is used. For the merged Nodule/Mass class the score is the larger of the Mass and Nodule probabilities. "
     "Pneumonia, Edema, Emphysema and Hernia have no counterpart among the VinBigData classes and are not evaluated "
     "externally. To compare like with like, we also report NIH-9, the mean NIH test AUROC over the same nine findings. "
     "Atelectasis and Pneumothorax have fewer than 70 positives in VinDr-CXR, so their AUROC values are noisy.")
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
bullets([[("RQ1, Accuracy. ", {"bold": True}),
          "Does a label-query head on frozen RAD-DINO tokens outperform end-to-end fine-tuning of DenseNet-121 on "
          "the official NIH split, and where does it stand among published results? (Sections 5.1 and 5.2)"],
         [("RQ2, Generalisation. ", {"bold": True}),
          "Does the advantage hold on radiographs from other hospitals, labelled by radiologists, without "
          "retraining? (Section 5.3)"],
         [("RQ3, Robustness. ", {"bold": True}),
          "Is the result stable across random seeds, and do the models make different errors that an ensemble can "
          "exploit? (Section 5.4)"],
         [("RQ4, Ablation. ", {"bold": True}),
          "Which component causes the gain: the head design, the lung crop or the choice of encoder? "
          "(Section 5.5)"],
         [("RQ5, Interpretability. ", {"bold": True}),
          "Do the label queries attend to plausible regions, and can their attention maps reveal shortcuts? "
          "(Section 5.6)"]])
h2("4.3  Compared models")
text("All models are trained on the NIH training set and selected on the NIH validation set. They fall into five "
     "groups:")
bullets([[("Frozen CNN and vision-language encoders + linear/MLP head: ", {"bold": True}),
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
     "2.5 to 97.5 percentile interval of $\\Delta^{(b)}$. Because the resamples are shared, the test accounts for the "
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
     "experiments share one implementation. The code is available at https://github.com/LukeZhen/CXR-CropEmbed. "
     "All models were run on NVIDIA T4 GPUs with mixed precision. " +
     T("settings") + " lists the hyper-parameters. None of them was tuned on the test set; the LQA head's settings "
     "were fixed before its first run and were not tuned afterwards. CheXFound " + c("chexfound") + " (ViT-L/16 "
     "with four register tokens " + c("registers") + " and SwiGLU feed-forward layers) is built with the official DINOv2 code and loaded "
     "with the authors' pretrained weights. Its input is 512×512 with per-image min-max scaling and ImageNet "
     "normalisation, as in the authors' evaluation transform; its 32×32 patch grid is pooled to the same 8×8 grid "
     "and the register tokens are discarded, which gives the same 65-token layout as for RAD-DINO.")
table("settings", "Training settings.", ["", "LQA head", "MLP head", "DenseNet-121 fine-tuning"],
      [["Input", "cached tokens 65×768", "cached vector", "224×224 image"],
       ["Trainable parameters", "0.76 M", "0.40 to 0.79 M", "6.97 M"],
       ["Optimiser", "AdamW " + c("adamw") + ", lr 5×10⁻⁴, wd 0.05", "AdamW, lr 10⁻³, wd 10⁻⁴", "Adam " + c("adam") + ", lr 10⁻⁴"],
       ["Schedule", "cosine, ≤ 30 epochs", "cosine, ≤ 60 epochs", "one-cycle, 8 epochs"],
       ["Batch size", "256", "1,024", "48"],
       ["Early stopping", "val mAUROC, patience 5", "val mAUROC, patience 8", "best val epoch"],
       ["Regularisation", "dropout 0.1", "dropout 0.3", "crop 0.85 to 1, ±7° rotation"],
       ["Seeds", "0, 1, 2", "0", "0"]],
      [1.4, 1.75, 1.6, 1.75])

# =================================================================================================
h1("5  Results")
h2("5.1  Main results on NIH ChestX-ray14")
text(T("main") + " gives the results on the official NIH test set. With seed 0 the LQA head on frozen RAD-DINO tokens "
     "reaches 0.826 [0.822, 0.830], and over three seeds it reaches 0.827 ± 0.001. End-to-end fine-tuning of DenseNet-121 "
     "reaches 0.808. The paired bootstrap difference is +0.018 (95% CI +0.015 to +0.021, p < 0.001). The same encoder "
     "with an MLP on the CLS token, as in our first version, stays between 0.801 and 0.802, which is 0.006 below "
     "fine-tuning (p = 0.002). The encoder is identical in both cases, so changing the head alone moves the frozen model "
     "from slightly worse than fine-tuning to clearly better, with only 0.76 M trained parameters.")
table("main", "Mean AUROC on the NIH official test set (25,596 images). CI: 95% bootstrap; ±: standard deviation "
      "over three seeds. Our method in bold.",
      ["Method", "Encoder", "Trained part", "mAUROC", "95% CI / ± std"],
      [["CheXpert DenseNet + MLP (full+crop)", "frozen", "head", "0.711", "0.705 to 0.716"],
       ["ImageNet DenseNet + MLP (crop)", "frozen", "head", "0.747", "0.742 to 0.752"],
       ["BiomedCLIP + MLP (full+crop)", "frozen", "head", "0.756", "0.751 to 0.761"],
       ["RAD-DINO + MLP, CLS (full)", "frozen", "head", "0.801", "0.797 to 0.806"],
       ["RAD-DINO + MLP, CLS (full+crop)", "frozen", "head", "0.802", "0.797 to 0.807"],
       ["RAD-DINO + MLP, CLS + mean patch", "frozen", "head", "0.815", "0.811 to 0.819"],
       ["DenseNet-121 fine-tuned (crop)", "trained", "all", "0.807", "0.803 to 0.811"],
       ["DenseNet-121 fine-tuned (full)", "trained", "all", "0.808", "0.804 to 0.812"],
       ["CheXFound + LQA head", "frozen", "head", "0.818", "± 0.001"],
       ["RAD-DINO + LQA head", "frozen", "head", "0.827", "± 0.001"],
       ["Ensemble: RAD-DINO LQA + fine-tune", "both", "both", "0.834", "± 0.001"],
       ["Ensemble: RAD-DINO LQA + CheXFound LQA", "frozen", "heads", "0.834", "± 0.001"]],
      [2.75, 0.75, 0.9, 0.75, 1.1], bold_rows=(9, 10, 11))
text(F("nih_label") + " breaks the comparison down by finding. The LQA "
     "head improves on fine-tuning for all 14 findings. The largest gains are on Emphysema (0.941 vs. 0.898), "
     "Pneumothorax (0.889 vs. 0.849), Pleural thickening (0.807 vs. 0.781) and Hernia (0.926 vs. 0.908). Two of these were "
     "weak points of our first version, whose CLS-token head trailed fine-tuning by 0.034 on Emphysema and by 0.037 on "
     "Hernia.")
figure("nih_label", "fig_per_label_v2.png", 4.6,
       "Per-finding AUROC on the NIH test set for fine-tuning, CheXFound + LQA and RAD-DINO + LQA (seed 0), "
       "sorted by our result. Our head is above fine-tuning on every finding.")
h2("5.2  Comparison with published results")
text(T("published") + " lists published results on the same official split. Results on random splits, such as the 0.841 of "
     "CheXNet " + c("chexnet") + ", are left out because they are not comparable. With a frozen encoder and a head of "
     "0.76 M parameters, our model (0.827) is above the published CNN results in the table, including DualCheXNet " +
     c("dualchexnet") + " (0.823), which trains two networks. It is on par with a fully fine-tuned X-ray foundation model, "
     "EVA-X-S, which reached 0.828 in an independent run " + c("seela") + ". It remains below the larger EVA-X-B " +
     c("evax") + " (0.835). We therefore do not claim state-of-the-art accuracy. The contribution is to reach this level "
     "without fine-tuning the encoder.")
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
     " and " + F("results") + "b). On the nine shared findings the RAD-DINO LQA head reaches 0.906 ± 0.003 and fine-tuning "
     "reaches 0.873, a paired bootstrap difference of +0.031 (95% CI +0.024 to +0.039, p < 0.001). On NIH the same nine "
     "findings give 0.813 and 0.794, a difference of only +0.019. The CLS-token MLP head of our first version could not be "
     "distinguished from fine-tuning on VinDr-CXR (−0.005, p = 0.20). Every model scores 0.08 to 0.09 higher on VinDr-CXR "
     "than on NIH. We attribute this mainly to the labels, which come from radiologists on VinDr-CXR, whereas the mined "
     "NIH labels are known to be noisy " + c("noise") + ". Scores should therefore be compared between models on one "
     "dataset and not between datasets.")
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
text(F("seeds") + " shows every seed. RAD-DINO + LQA varies by at most 0.0024 between seeds on NIH (0.826 to 0.828) "
     "and by 0.006 on VinDr-CXR (0.904 to 0.910). Its margin over fine-tuning is +0.018 and +0.031, several times larger, "
     "so the advantage does not come from a lucky seed. CheXFound + LQA varies more on VinDr-CXR (0.883 to 0.894).")
figure("seeds", "arxiv/fig_seeds.png", 6.3,
       "Seed-to-seed stability. Each marker is one seed (0, 1, 2); bars show mean ± std. The dashed line is "
       "fine-tuned DenseNet-121. (a) NIH official test, 14 findings. (b) VinDr-CXR, 9 findings, without retraining.")
text(F("agreement") + " measures how similarly the models rank the test images: the Spearman correlation of their "
     "scores, averaged over the 14 findings. The three RAD-DINO heads agree strongly with one another "
     "(ρ from 0.81 to 0.88), whereas our LQA head agrees much less with fine-tuned DenseNet-121 (0.71) and with "
     "CheXFound + LQA (0.76). Models that rank images differently make partly independent errors, which explains "
     "why averaging them helps: relative to RAD-DINO + LQA alone, the ensemble with fine-tuning gains +0.007 on NIH "
     "and +0.008 on VinDr-CXR, and the ensemble with CheXFound + LQA gains +0.007 and +0.009.")
figure("agreement", "arxiv/fig_agreement.png", 3.9,
       "Agreement between models on the NIH test set: Spearman correlation of the predicted scores, averaged over "
       "the 14 findings. Lower agreement means more complementary errors and larger ensemble gains.")
h2("5.5  Ablation studies")
h3("Effect of the head design.")
text(T("head") + " and " + F("results") + "c compare heads on the same token cache. Adding the mean of the patch tokens to "
     "the CLS token already improves mAUROC by +0.014, so the patch tokens hold information that the CLS token lacks. "
     "Using label-specific attention in place of the mean adds another +0.011, which brings the total gain over the "
     "CLS-token head to +0.025. On CheXFound the same comparison gives +0.027 on NIH and +0.086 on VinDr-CXR. The benefit "
     "of attending to patch tokens is therefore not specific to one encoder.")
table("head", "Head ablation on frozen RAD-DINO tokens (NIH test, seed 0; paired bootstrap, A − B). Rows with our "
      "LQA head in bold.",
      ["A vs. B", "Δ mAUROC", "95% CI", "p"],
      [["CLS + mean patch vs. CLS", "+0.014", "0.011 to 0.016", "< 0.001"],
       ["LQA vs. CLS + mean patch", "+0.011", "0.009 to 0.013", "< 0.001"],
       ["LQA vs. CLS", "+0.025", "0.022 to 0.027", "< 0.001"],
       ["LQA vs. fine-tuning", "+0.018", "0.015 to 0.021", "< 0.001"]],
      [2.4, 0.9, 1.3, 0.8], bold_rows=(1, 2, 3))
h3("Effect of lung cropping.")
text("Cropping helps only the generic ImageNet encoder (+0.021 with a linear head, +0.010 with an "
     "MLP head, p < 0.001; " + T("crop") + " and " + F("crop") + "). For RAD-DINO the effect is zero (p = 0.44), and "
     "fine-tuning does not benefit either (p = 0.56). The embeddings suggest a reason. The median cosine similarity between "
     "the full-image and the crop embedding of the same image is 0.994 for RAD-DINO, but 0.933 for the CheXpert DenseNet, "
     "0.833 for BiomedCLIP and 0.714 for ImageNet. This agrees with DINO training, which matches the outputs for different "
     "crops of one image " + c("dino") + " and so makes the CLS token insensitive to cropping. We therefore build the token "
     "cache from full images only, which also removes the segmentation step from the pipeline.")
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
text("Among the encoders tested with a CLS-token head, RAD-DINO is clearly the strongest. It reaches 0.802, while the "
     "others reach at most 0.756 (+0.046 over BiomedCLIP, p < 0.001). The DenseNet trained on CheXpert labels is the "
     "weakest (0.711), possibly because the last layer of a supervised model keeps mainly what its training labels "
     "required. To test whether the LQA result depends on RAD-DINO, we trained the identical head on "
     "CheXFound tokens (" + T("encoder") + "). CheXFound is weaker than RAD-DINO with every head, although it is the larger "
     "model. The difference on NIH is 0.011 to 0.012 with the MLP heads and 0.008 with the LQA head (95% CI −0.011 to "
     "−0.006, p < 0.001), and on VinDr-CXR it is 0.021 (p < 0.001). CheXFound + LQA still outperforms fine-tuning on both "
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
text("Two caveats apply. We use only the last layer of CheXFound, whereas its GLoRI head draws on the last four layers " +
     c("chexfound") + ". Pooling from 32×32 to 8×8 also treats the two patch grids differently, because RAD-DINO starts from "
     "37×37. The comparison is therefore between the two encoders inside our pipeline and says nothing about "
     "CheXFound with its own head. The two encoders are nevertheless complementary (" + F("agreement") + "): their "
     "validation-weighted ensemble improves on CheXFound alone by +0.016 on NIH and +0.029 on VinDr-CXR (both "
     "p < 0.001), reaching 0.834 and 0.915 without any fine-tuning.")
h2("5.6  Qualitative analysis of attention maps")
text(F("attn14") + " shows all 14 queries of the trained RAD-DINO head on four NIH test images, with each map averaged over "
     "the eight heads and upsampled from the 8×8 grid. Different queries attend to different regions of the same image, so "
     "the head does not collapse to one global summary. In (a), labelled Nodule, the Nodule query (p = 0.58) attends to "
     "the left lung and the hilum. The Effusion query gives an even higher score (p = 0.83) and attends to the left "
     "costophrenic angle. Because NIH labels are mined from reports, we cannot tell whether this is a false positive or a "
     "finding missing from the label. In (b), labelled Atelectasis and Effusion, both labelled queries (p = 0.56 and 0.53) "
     "attend to the right lower zone and the costophrenic angle. In (c), labelled Emphysema and Pneumothorax, both findings "
     "also receive the highest scores (p = 0.55 and 0.47), but the Emphysema query attends to the lateral chest wall and "
     "not to the lung, so its high score should not be taken as evidence of emphysema in the lung tissue. Panel (d), "
     "labelled Effusion, is a less certain case: Effusion scores 0.35, and Edema, which is not in the label, scores 0.44.")
figure("attn14", "arxiv/fig_attn14.png", 6.5,
       "All 14 label queries of our RAD-DINO LQA head on four NIH test images (a) to (d). Orange frames mark the findings "
       "in the NIH label of the image, and the number in each map is the predicted probability. Maps are averaged over the "
       "eight attention heads and upsampled from the 8×8 token grid.")
text(F("detection") + " shows detection results on four further NIH test images. The model gives a probability per finding, "
     "so a threshold is needed to call a finding detected. For each finding we use the quantile of the validation scores "
     "at which the share of flagged images equals the prevalence of the finding in the dataset. The head detects six of "
     "the ten labelled findings in these images and flags three findings that are not in the label. The missed findings are "
     "two nodules, one emphysema and one cardiomegaly. The boxes come from the attention of the matching query. They show "
     "which region the score was pooled from, and no box annotations were used for training or for checking them.")
figure("detection", "arxiv/fig_detection.png", 6.5,
       "Detection results of our RAD-DINO LQA head on four NIH test images. A box surrounds the attention peak of each "
       "correctly detected finding, given with its probability, and shading marks all regions above 60% of the peak. Boxes "
       "are derived from attention and are not lesion annotations. Below each image: labelled findings that were "
       "detected, labelled findings that were missed, and detected findings that are not in the NIH label.")
text(F("attn_top") + " shows, for four findings, the positive test image on which the head is most confident. The "
     "Cardiomegaly query attends to the cardiac silhouette and the borders of the heart, the Effusion query to the "
     "lower lateral chest wall and costophrenic angle, and the Mass query to the hilar regions. The maps are coarse "
     "(each cell covers 1/64 of the image) and show where the head pooled features from; they are not a "
     "segmentation of the lesion.")
figure("attn_top", "../../results/attn/attn_maps.png", 4.0,
       "Attention of the Cardiomegaly, Effusion, Pneumothorax and Mass queries of our RAD-DINO LQA head on the test "
       "image with the highest predicted probability for each finding (top: input; bottom: attention averaged over "
       "heads).")
text("The maps can also reveal a known failure. On the most confident Pneumothorax image of the CheXFound head (" +
     F("shortcut") + "), the Pneumothorax query attends to a chest drain and not to the pleural line. Drains are placed "
     "to treat a pneumothorax, so in NIH they often appear together with the label, and models are known to use them as a "
     "shortcut " + c("oakden") + ". A classifier on the CLS token gives no such hint.")
figure("shortcut", "fig_shortcut_ptx.png", 0.96,
       "A shortcut: the Pneumothorax query of the CheXFound LQA head attends to a chest drain (bottom) rather than "
       "to the pleural line.")

# =================================================================================================
h1("6  Discussion")
h2("6.1  Why the label-query head works")
text("The results support the view that our first version was limited by the readout and not by the features of the "
     "encoder. DINO training makes the CLS token similar for different crops of an image " + c("dino") + ". The token "
     "therefore describes the radiograph as a whole, and it carries less information about where an abnormality lies, or "
     "whether a small one is present at all. The patch tokens keep this information, as the gain of +0.014 from simple "
     "mean pooling shows, and the label queries let each finding select its own regions (" + F("attn14") + "). On NIH the "
     "gains are largest for Emphysema, Pneumothorax and Pleural thickening, which depend on local texture or on the "
     "periphery of the lungs. This fits the small-lesion analysis of Muthyala et al. " + c("smallsig") + " and the "
     "attention-pooling results of Gupta et al. " + c("gupta") + " on MIMIC-CXR.")
h2("6.2  Generalisation and clinical implications")
text("The margin over fine-tuning grows from +0.018 on NIH to +0.031 on VinDr-CXR. We did not test the cause, but a "
     "plausible explanation is that a fine-tuned network adapts all of its weights to the images and the noisy labels of "
     "one hospital, whereas RAD-DINO was pretrained on data from several sources and only 0.76 M parameters are fitted to "
     "NIH. Two properties are useful in practice. A new site or a new label set requires training the head again but not "
     "the encoder. In addition, every prediction comes with an attention map for its finding, which can help to notice "
     "shortcuts such as chest drains before a model is used.")
h2("6.3  Limitations and future work")
bullets([["NIH labels are mined from reports and are noisy " + c("noise") + ", which limits the measurable AUROC. "
          "VinDr-CXR covers only 9 of the 14 findings, and two of them have fewer than 70 positives."],
         "RAD-DINO and CheXFound saw NIH images (without labels) during self-supervised pretraining, and the PSPNet "
         "was trained on a subset of NIH images. No encoder used NIH labels, but a domain advantage is possible.",
         "The hyper-parameters of the LQA head were not tuned, and CheXFound was used with its last layer only.",
         "Attention maps and the boxes derived from them are coarse (8×8) and qualitative. They were not evaluated against "
         "lesion annotations.",
         "Fine-tuning was run with one seed and without extensive tuning.",
         "Future work: multi-layer tokens, a finer token grid, DeLong tests, calibration on the external site, and "
         "quantitative evaluation of the attention maps with VinDr-CXR bounding boxes."])

h1("7  Conclusion")
text("We presented Crop-then-Embed, which runs a frozen chest X-ray foundation model once, caches its patch tokens and "
     "trains only a label-query attention head on them. On the official NIH ChestX-ray14 split the head reaches a mean "
     "AUROC of 0.827 ± 0.001 with 0.76 M trained parameters. This is better than an end-to-end fine-tuned DenseNet-121 on "
     "all 14 findings, and the margin grows to +0.031 on VinDr-CXR. The ablations locate the gain in the patch tokens and "
     "not in lung cropping. The same head also works on a second encoder, although RAD-DINO is the stronger of the two in "
     "our setting. The results suggest that, before fine-tuning a chest X-ray foundation model, it is worth checking "
     "whether a better readout of its frozen tokens is already enough.")

h1("References")
for i, (_, r) in enumerate(REFS, 1):
    p = para([f"[{i}]\t{r}"], WD_ALIGN_PARAGRAPH.LEFT, 9, after=3)
    p.paragraph_format.left_indent = Inches(0.35)
    p.paragraph_format.first_line_indent = Inches(-0.35)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(0.35))

assert figure.n == len(FIGS) and table.n == len(TABS)
__import__("paper_common").keep_full_resolution(doc)
doc.save(OUT)
print("wrote", OUT, "| figures", figure.n, "| tables", table.n, "| equations", len(EQ))
