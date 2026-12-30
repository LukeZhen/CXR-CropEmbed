"""Shared metadata of the paper, used by build_paper_yzu.py, build_paper_arxiv.py and make_overleaf.py."""

ADVISOR = "Prof. Naeem Ul Islam"          # cover page of the YZU format
ADVISOR_NAME = "Naeem Ul Islam"           # author block; corresponding author
try:                                   # e-mails live in a git-ignored file; public builds simply omit them
    from authors_private import EMAILS
except ImportError:
    EMAILS = {}
ADVISOR_MAIL = EMAILS.get(ADVISOR_NAME, "")

REFS = [
    ("wang", "X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, \"ChestX-ray8: Hospital-scale chest "
             "X-ray database and benchmarks on weakly-supervised classification and localization of common thorax "
             "diseases,\" in Proc. CVPR, 2017."),
    ("chexnet", "P. Rajpurkar et al., \"CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep "
                "learning,\" arXiv:1711.05225, 2017."),
    ("baltruschat", "I. M. Baltruschat, H. Nickisch, M. Grass, T. Knopp, and A. Saalbach, \"Comparison of deep "
                    "learning approaches for multi-label chest X-ray classification,\" Scientific Reports, vol. 9, art. 6381, 2019."),
    ("guendel", "S. Guendel et al., \"Learning to recognize abnormalities in chest X-rays with location-aware dense "
                "networks,\" in Proc. CIARP, LNCS vol. 11401, pp. 757–765, 2019."),
    ("sdfn", "H. Liu et al., \"SDFN: Segmentation-based deep fusion network for thoracic disease classification in "
             "chest X-ray images,\" Computerized Medical Imaging and Graphics, vol. 75, pp. 66–73, 2019."),
    ("dualchexnet", "B. Chen, J. Li, X. Guo, and G. Lu, \"DualCheXNet: Dual asymmetric feature learning for "
                    "thoracic disease classification in chest X-rays,\" Biomedical Signal Processing and Control, "
                    "vol. 53, art. 101554, 2019."),
    ("swinchex", "S. Taslimi, S. Taslimi, N. Fathi, M. Salehi, and M. H. Rohban, \"SwinCheX: Multi-label "
                 "classification on chest X-ray images with transformers,\" arXiv:2206.04246, 2022."),
    ("mae", "J. Xiao, Y. Bai, A. Yuille, and Z. Zhou, \"Delving into masked autoencoders for multi-label thorax "
            "disease classification,\" in Proc. WACV, 2023."),
    ("evax", "J. Yao et al., \"EVA-X: A foundation model for general chest X-ray analysis with self-supervised "
             "learning,\" arXiv:2405.05237, 2024."),
    ("seela", "A. Seelaboyina and I. Khan, \"Is a CNN-Transformer ensemble worth it when a chest X-ray foundation "
              "model is available?\" arXiv:2611.13014, 2026."),
    ("dinov2", "M. Oquab et al., \"DINOv2: Learning robust visual features without supervision,\" TMLR, 2024."),
    ("raddino", "F. Pérez-García et al., \"Exploring scalable medical image encoders beyond text supervision,\" "
                "Nature Machine Intelligence, vol. 7, pp. 119–130, 2025."),
    ("chexfound", "Z. Yang et al., \"Chest X-ray foundation model with global and local representations "
                  "integration,\" IEEE Trans. Med. Imaging, vol. 44, no. 12, pp. 4787–4799, 2025."),
    ("raydino", "L. Moutakanni et al., \"Advancing human-centric AI for robust X-ray analysis through holistic "
                "self-supervised learning,\" arXiv:2405.01469, 2024."),
    ("biomedclip", "S. Zhang et al., \"BiomedCLIP: A multimodal biomedical foundation model pretrained from fifteen "
                   "million scientific image-text pairs,\" arXiv:2303.00915, 2023."),
    ("sellergren", "A. B. Sellergren et al., \"Simplified transfer learning for chest radiography models using less "
                   "data,\" Radiology, vol. 305, no. 2, pp. 454–465, 2022."),
    ("smallsig", "R. Muthyala et al., \"Frozen foundation-model embeddings discard small-lesion signal in chest "
                 "radiography: Implications for pre-deployment evaluation,\" arXiv:2606.11606, 2026."),
    ("mldecoder", "T. Ridnik, G. Sharir, A. Ben-Cohen, E. Ben-Baruch, and A. Noy, \"ML-Decoder: Scalable and "
                  "versatile classification head,\" in Proc. WACV, 2023."),
    ("q2l", "S. Liu, L. Zhang, X. Yang, H. Su, and J. Zhu, \"Query2Label: A simple transformer way to multi-label "
            "classification,\" arXiv:2107.10834, 2021."),
    ("gupta", "D. Gupta, E. A. M. Stanley, F. De Sousa Ribeiro, S. R. Desai, and B. Glocker, \"Subgroup "
              "performance analysis of adaptation strategies for chest X-ray foundation models,\" "
              "in Proc. MICCAI Workshop on Fairness of AI in Medical Imaging (FAIMI), 2026."),
    ("vindr", "H. Q. Nguyen et al., \"VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations,\" "
              "Scientific Data, vol. 9, art. 429, 2022."),
    ("zech", "J. R. Zech et al., \"Variable generalization performance of a deep learning model to detect pneumonia "
             "in chest radiographs: A cross-sectional study,\" PLOS Medicine, 2018."),
    ("degrave", "A. J. DeGrave, J. D. Janizek, and S.-I. Lee, \"AI for radiographic COVID-19 detection selects "
                "shortcuts over signal,\" Nature Machine Intelligence, 2021."),
    ("oakden", "L. Oakden-Rayner, J. Dunnmon, G. Carneiro, and C. Ré, \"Hidden stratification causes clinically "
               "meaningful failures in machine learning for medical imaging,\" in Proc. ACM CHIL, 2020."),
    ("xrv", "J. P. Cohen et al., \"TorchXRayVision: A library of chest X-ray datasets and models,\" in Proc. MIDL, "
            "2022."),
    ("pspnet", "H. Zhao, J. Shi, X. Qi, X. Wang, and J. Jia, \"Pyramid scene parsing network,\" in Proc. CVPR, 2017."),
    ("chestdet", "J. Lian et al., \"A structure-aware relation network for thoracic diseases detection and "
                 "segmentation,\" IEEE Trans. Med. Imaging, 2021."),
    ("vit", "A. Dosovitskiy et al., \"An image is worth 16x16 words: Transformers for image recognition at scale,\" "
            "in Proc. ICLR, 2021."),
    ("vaswani", "A. Vaswani et al., \"Attention is all you need,\" in Proc. NeurIPS, 2017."),
    ("densenet", "G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, \"Densely connected convolutional "
                 "networks,\" in Proc. CVPR, 2017."),
    ("adamw", "I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in Proc. ICLR, 2019."),
    ("hanley", "J. A. Hanley and B. J. McNeil, \"The meaning and use of the area under a receiver operating "
               "characteristic (ROC) curve,\" Radiology, vol. 143, no. 1, pp. 29–36, 1982."),
    ("efron", "B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. Chapman & Hall, 1993."),
    ("detr", "N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, \"End-to-end object "
             "detection with transformers,\" in Proc. ECCV, 2020."),
    ("delciello", "A. del Ciello, P. Franchi, A. Contegiacomo, G. Cicchetti, L. Bonomo, and A. R. Larici, \"Missed lung "
                  "cancer: when, where, and why?\" Diagnostic and Interventional Radiology, vol. 23, no. 2, "
                  "pp. 118–126, 2017."),
    ("imagenet", "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, \"ImageNet: A large-scale hierarchical "
                 "image database,\" in Proc. CVPR, 2009."),
    ("noise", "L. Oakden-Rayner, \"Exploring large scale public medical image datasets,\" arXiv:1907.12720, 2019."),
    ("chexpert", "J. Irvin et al., \"CheXpert: A large chest radiograph dataset with uncertainty labels and expert "
                 "comparison,\" in Proc. AAAI, 2019."),
    ("mimic", "A. E. W. Johnson et al., \"MIMIC-CXR-JPG, a large publicly available database of labeled chest "
              "radiographs,\" arXiv:1901.07042, 2019."),
    ("cxrlt", "G. Holste et al., \"Towards long-tailed, multi-label disease classification from chest X-ray: Overview "
              "of the CXR-LT challenge,\" Medical Image Analysis, art. 103224, 2024."),
    ("dino", "M. Caron et al., \"Emerging properties in self-supervised vision transformers,\" in Proc. ICCV, 2021."),
    ("adam", "D. P. Kingma and J. Ba, \"Adam: A method for stochastic optimization,\" in Proc. ICLR, 2015."),
    ("onecycle", "L. N. Smith and N. Topin, \"Super-convergence: Very fast training of neural networks using large "
                 "learning rates,\" arXiv:1708.07120, 2017."),
    ("registers", "T. Darcet, M. Oquab, J. Mairal, and P. Bojanowski, \"Vision transformers need registers,\" in Proc. "
                  "ICLR, 2024."),
    ("cam", "B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, and A. Torralba, \"Learning deep features for discriminative "
            "localization,\" in Proc. CVPR, 2016."),
]


def _in_citation_order(refs):
    """Number the references in the order in which the text (build_paper_arxiv.py) first cites them."""
    import os
    import re
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_paper_arxiv.py"), encoding="utf-8").read()
    src = src[src.index('h1("1  Introduction")'):src.index('h1("References")')]
    order = []
    for grp in re.findall(r'\bc\(((?:"\w+"(?:,\s*)?)+)\)', src):
        order += [k for k in re.findall(r'"(\w+)"', grp) if k not in order]
    keys = [k for k, _ in refs]
    assert sorted(order) == sorted(keys), set(order) ^ set(keys)
    return sorted(refs, key=lambda r: order.index(r[0]))


REFS = _in_citation_order(REFS)


# ---- LaTeX -> MathML for the Word builders --------------------------------------------------------
# latex2mathml writes \mathbf{T} as the Unicode "mathematical bold" character U+1D413. Many PDF viewers
# (browsers, WPS) have no glyph for those code points and show boxes, so bold letters and digits are written
# as plain ASCII with mathvariant="bold" instead.
import re as _re

from latex2mathml.converter import convert as _convert


def _plain_bold(m):
    tag, attrs, cp = m.group(1), m.group(2), int(m.group(3), 16)
    if 0x1D400 <= cp <= 0x1D419:
        ch = chr(ord("A") + cp - 0x1D400)
    elif 0x1D41A <= cp <= 0x1D433:
        ch = chr(ord("a") + cp - 0x1D41A)
    elif 0x1D7CE <= cp <= 0x1D7D7:
        ch = chr(ord("0") + cp - 0x1D7CE)
    else:
        return m.group(0)
    return f'<{tag}{attrs} mathvariant="bold">{ch}</{tag}>'


def tex2mml(tex):
    mml = _re.sub(r"<(mi|mn)([^>]*)>&#x(1D[0-9A-Fa-f]{3});</\1>", _plain_bold, _convert(tex))
    left = _re.findall(r"&#x(1[0-9A-Fa-f]{4});", mml)
    assert not left, f"astral math characters left in {tex!r}: {left}"
    return mml


# Word draws italic and bold math letters with Cambria Math "mathematical alphanumeric" glyphs (U+1D400+),
# which some PDF viewers cannot display. Letter runs are therefore written as normal-text runs (m:nor) in
# Times New Roman italic/bold; operators, digits, fractions and radicals stay native Word math.
_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_XSL = None
_LETTERS = _re.compile(r"([A-Za-z\u0391-\u03A9\u03B1-\u03C9\u03D1\u03D5\u03F5]+)")
_BOLD = _re.compile(r"([0-9A-Za-z\u0391-\u03A9\u03B1-\u03C9\u03D1\u03D5\u03F5]+)")


def _math_run(text, sty):
    from lxml import etree
    r = etree.Element(f"{{{_M}}}r")
    if sty:
        rp = etree.SubElement(r, f"{{{_M}}}rPr")
        etree.SubElement(rp, f"{{{_M}}}sty").set(f"{{{_M}}}val", sty)
    t = etree.SubElement(r, f"{{{_M}}}t")
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return r


def _text_run(text, bold, italic, font="Times New Roman"):
    from lxml import etree
    r = etree.Element(f"{{{_M}}}r")
    etree.SubElement(etree.SubElement(r, f"{{{_M}}}rPr"), f"{{{_M}}}nor")
    wr = etree.SubElement(r, f"{{{_W}}}rPr")
    f = etree.SubElement(wr, f"{{{_W}}}rFonts")
    for a in ("ascii", "hAnsi", "cs"):
        f.set(f"{{{_W}}}{a}", font)
    if bold:
        etree.SubElement(wr, f"{{{_W}}}b")
    if italic:
        etree.SubElement(wr, f"{{{_W}}}i")
    t = etree.SubElement(r, f"{{{_M}}}t")
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return r


def tex2omml(tex):
    """LaTeX -> OMML element (m:oMath) that renders in every PDF viewer."""
    from lxml import etree
    global _XSL
    if _XSL is None:
        _XSL = etree.XSLT(etree.parse(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"))
    om = etree.fromstring(etree.tostring(_XSL(etree.fromstring(tex2mml(tex))).getroot()))
    for r in list(om.iter(f"{{{_M}}}r")):
        t = r.find(f"{{{_M}}}t")
        if t is None or not t.text:
            continue
        sty_el = r.find(f"{{{_M}}}rPr/{{{_M}}}sty")
        sty = sty_el.get(f"{{{_M}}}val") if sty_el is not None else None
        bold, italic = sty in ("b", "bi"), sty in (None, "i", "bi")
        pat = _BOLD if bold else _LETTERS             # bold digits are math alphanumerics too
        if sty == "p" or not pat.search(t.text):
            continue                                  # upright letters / operators / digits are plain Unicode
        new = []
        for k, seg in enumerate(pat.split(t.text)):
            if not seg:
                continue
            new.append(_text_run(seg, bold, italic) if k % 2 else _math_run(seg, "b" if bold else None))
        parent = r.getparent()
        i = parent.index(r)
        parent.remove(r)
        for j, n in enumerate(new):
            parent.insert(i + j, n)
    return om


def keep_full_resolution(doc):
    """Word otherwise downsamples pictures to about 200 dpi when it saves or exports a PDF."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from lxml import etree
    st = doc.settings.element
    if st.find(qn("w:doNotAutoCompressPictures")) is None:
        el = OxmlElement("w:doNotAutoCompressPictures")
        after = [st.find(qn("w:" + t)) for t in ("compat", "rsids", "themeFontLang", "clrSchemeMapping", "decimalSymbol")]
        nxt = next((a for a in after if a is not None), None)
        nxt.addprevious(el) if nxt is not None else st.append(el)
    w14 = "http://schemas.microsoft.com/office/word/2010/wordml"
    for old in st.findall(f"{{{w14}}}defaultImageDpi"):
        st.remove(old)
    d = etree.SubElement(st, f"{{{w14}}}defaultImageDpi", nsmap={"w14": w14})
    d.set(f"{{{w14}}}val", "32767")
