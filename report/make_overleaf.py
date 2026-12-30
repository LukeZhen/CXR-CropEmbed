"""
Turn the arXiv-style paper (report/build_paper_arxiv.py) into an Overleaf project:
    report/overleaf/main.tex + report/overleaf/figures/*.png  ->  report/CropEmbed_overleaf.zip

The body text, tables, equations and references are taken from build_paper_arxiv.py itself (its helper calls are
re-executed with LaTeX-emitting versions), so the Word and LaTeX versions cannot drift apart.

    python report/make_overleaf.py          arXiv-style preprint  -> report/overleaf/, CropEmbed_overleaf.zip
    python report/make_overleaf.py ieee     IEEE conference (IEEEtran, two columns)
                                            -> report/overleaf_ieee/, CropEmbed_overleaf_IEEE.zip
    then on Overleaf: New Project -> Upload Project -> the zip (pdfLaTeX)
"""
import os
import re
import shutil
import sys
import types
import zipfile

STYLE = (sys.argv[1] if len(sys.argv) > 1 else "arxiv").lower()
assert STYLE in ("arxiv", "ieee"), STYLE
IEEE = STYLE == "ieee"
PUBLIC = "public" in [a.lower() for a in sys.argv[2:]]      # repo copy: paper/<style>/, no e-mails, no zip
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "build_paper_arxiv.py"), encoding="utf-8").read()
OUT = (os.path.join(HERE, "..", "paper", STYLE) if PUBLIC
       else os.path.join(HERE, "overleaf_ieee" if IEEE else "overleaf"))
ZIP = None if PUBLIC else os.path.join(HERE, "CropEmbed_overleaf_IEEE.zip" if IEEE else "CropEmbed_overleaf.zip")
# IEEE layout: figures/tables that span both columns; the rest fit one column
IEEE_WIDE_FIGS = {"detection", "overview", "head", "data", "protocol", "results", "seeds", "crop", "attn14", "attn_top"}
IEEE_COL_FRAC = {"shortcut": 0.5}
IEEE_WIDE_FRAC = {"overview": 0.84, "head": 0.86, "attn14": 0.78, "detection": 0.90, "results": 0.95}
IEEE_WIDE_TABS = {"related", "main", "settings"}
COL_IN, TEXT_IN = 3.45, 7.0
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(os.path.join(OUT, "figures"))

ns = {}
exec(SRC[SRC.index("TITLE = ("):SRC.index("TEXT_W =")], ns)          # TITLE, AUTHORS, AFFIL, DATE
if PUBLIC:
    ns["AUTHORS"] = [(n, "") for n, _ in ns["AUTHORS"]]
import sys  # noqa: E402
sys.path.insert(0, HERE)
from paper_common import ADVISOR_MAIL, ADVISOR_NAME, REFS  # noqa: E402
KEYS = {k for k, _ in REFS}

# ---- text escaping -------------------------------------------------------------------------------------
UNI = {"×": r"\ensuremath{\times}", "−": r"\ensuremath{-}", "±": r"\ensuremath{\pm}", "≥": r"\ensuremath{\geq}",
       "≤": r"\ensuremath{\leq}", "→": r"\ensuremath{\rightarrow}", "ρ": r"\ensuremath{\rho}",
       "Δ": r"\ensuremath{\Delta}", "—": "---", "–": "--", "‡": r"\ddag{}", "·": r"\ensuremath{\cdot}",
       "≈": r"\ensuremath{\approx}", "°": r"\ensuremath{^{\circ}}", "é": r"\'{e}", "í": r"\'{\i}",
       "ö": r"\"{o}", "ü": r"\"{u}", "ç": r"\c{c}", "’": "'", "…": r"\dots{}", "\u00a0": "~"}
SUP = {"⁻⁴": r"\ensuremath{^{-4}}", "⁻³": r"\ensuremath{^{-3}}", "⁻¹": r"\ensuremath{^{-1}}"}
PH = re.compile("\x01(\\w+):([^\x02]*)\x02")


def _esc_plain(s):
    for a, b in SUP.items():
        s = s.replace(a, b)
    out = []
    for ch in s:
        if ch in "&%#_":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch in UNI:
            out.append(UNI[ch])
        else:
            out.append(ch)
    s = "".join(out)
    return re.sub(r'"([^"]*)"', r"``\1''", s)


def _ph(m):
    kind, arg = m.group(1), m.group(2)
    if kind == "cite":
        return r"~\cite{" + arg + "}"
    return {"fig": "Figure~", "tab": "Table~", "eq": "Eq.~"}[kind] + r"\ref{" + kind + ":" + arg + "}"


def esc(s):
    """Escape a run of body text; $...$ stays math, placeholders become \\cite / \\ref."""
    parts = s.split("$")
    assert len(parts) % 2 == 1, "unbalanced $ in: " + s[:80]
    out = []
    for k, seg in enumerate(parts):
        if k % 2:
            out.append("$" + seg.replace(r"\mathbb{1}", r"\mathbf{1}") + "$")
        else:
            pieces, last = [], 0
            for m in PH.finditer(seg):
                pieces.append(_esc_plain(seg[last:m.start()]).rstrip(" ") if m.group(1) == "cite"
                              else _esc_plain(seg[last:m.start()]))
                pieces.append(_ph(m))
                last = m.end()
            pieces.append(_esc_plain(seg[last:]))
            out.append("".join(pieces))
    return re.sub(r"https://github\.com/[\w/-]+", lambda m: "\\url{" + m.group(0) + "}", "".join(out))


def runs_tex(runs):
    out = []
    for item in runs:
        txt, o = (item, {}) if isinstance(item, str) else item
        t = esc(txt)
        if o.get("bold") and o.get("italic"):
            t = r"\textbf{\textit{" + t + "}}"
        elif o.get("bold"):
            t = r"\textbf{" + t + "}"
        elif o.get("italic"):
            t = r"\textit{" + t + "}"
        elif o.get("mono"):
            t = r"\texttt{" + t + "}"
        out.append(t)
    return "".join(out)


# ---- LaTeX-emitting replacements of the builder's helpers ----------------------------------------------
L = []          # body lines
FIGFILES = {}


def c(*keys):
    assert all(k in KEYS for k in keys)
    return "\x01cite:" + ",".join(keys) + "\x02"


def F(k):
    return "\x01fig:" + k + "\x02"


def T(k):
    return "\x01tab:" + k + "\x02"


def E(k):
    return "\x01eq:" + k + "\x02"


def _title(t):
    return re.sub(r"^\d+(\.\d+)*\s+", "", t.strip())


def _num(t):
    m = re.match(r"^(\d+(?:\.\d+)*)\s+", t.strip())
    return m.group(1) if m else None


def h1(t):
    n = _num(t)
    L.append("\n\\section{" + esc(_title(t)) + "}" + (f"\\label{{sec:{n}}}" if n else ""))


def h2(t):
    n = _num(t)
    L.append("\n\\subsection{" + esc(_title(t)) + "}" + (f"\\label{{sec:{n}}}" if n else ""))


def section_refs(s):
    """'Section 5.5' / 'Sections 3.4 and 3.5' in the text -> \\ref, so the numbers follow the class's own
    numbering (IEEE uses I, II, ... and A, B, ...)."""
    s = re.sub(r"\bSections (\d+(?:\.\d+)?) and (\d+(?:\.\d+)?)",
               lambda m: f"Sections~\\ref{{sec:{m.group(1)}}} and~\\ref{{sec:{m.group(2)}}}", s)
    return re.sub(r"\bSection (\d+(?:\.\d+)?)(?![\d.]*\d)", lambda m: f"Section~\\ref{{sec:{m.group(1)}}}", s)


def h3(t):
    L.append("\n\\paragraph{" + esc(t.rstrip(".")) + ("}" if IEEE else ".}"))       # IEEEtran adds its own colon


def text(*runs):
    L.append("\n" + runs_tex(runs))


def bullets(items):
    L.append("\n\\begin{itemize}")
    for it in items:
        L.append("  \\item{} " + runs_tex(it if isinstance(it, (list, tuple)) else [it]))
    L.append("\\end{itemize}")


def eq(tex, key):
    tex = tex.replace(r"\mathbb{1}", r"\mathbf{1}")
    L.append("\\begin{equation}\n  " + tex + "\n  \\label{eq:" + key + "}\n\\end{equation}")


DPI = 400
LOW_DPI = []


def save_light(src, stem, width_in, max_kb=1500):
    """Store each figure at 400 dpi of its printed width (flattened to RGB; high-quality JPEG when a photo-like
    PNG would be so large that it slows down the Overleaf compile)."""
    max_w = round(DPI * width_in)
    from PIL import Image
    im = Image.open(src)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    elif im.width < 0.99 * max_w:
        LOW_DPI.append((os.path.basename(stem), round(im.width / width_in)))
    im.save(stem + ".png", optimize=True, dpi=(DPI, DPI))
    if os.path.getsize(stem + ".png") <= max_kb * 1024:
        return os.path.basename(stem) + ".png"
    os.remove(stem + ".png")
    im.save(stem + ".jpg", quality=95, subsampling=0, optimize=True, dpi=(DPI, DPI))
    return os.path.basename(stem) + ".jpg"


def figure(key, path, width, caption):
    src = os.path.normpath(os.path.join(HERE, "figures", path))
    env_ = "figure"
    if IEEE:
        wide = key in IEEE_WIDE_FIGS
        env_, frac, where = (("figure*", IEEE_WIDE_FRAC.get(key, 1.0), "[!t]") if wide
                             else ("figure", IEEE_COL_FRAC.get(key, 1.0), "[!t]"))
    else:
        frac, where = min(1.0, round(width / 6.5, 3)), "[htbp]"
    page_w = (7.16 if key in IEEE_WIDE_FIGS else 3.5) if IEEE else 6.5
    name = save_light(src, os.path.join(OUT, "figures", key), frac * page_w)
    FIGFILES[key] = name
    L.append(f"\n\\begin{{{env_}}}{where}\n  \\centering\n  \\includegraphics[width={frac}" +
             "\\linewidth]{figures/" + name + "}\n  \\caption{" + esc(caption) + "}\n  \\label{fig:" + key +
             f"}}\n\\end{{{env_}}}")


def B(row):
    return ["**" + v for v in row]


def table(key, caption, header, rows, widths, bold_rows=(), note=None, left_cols=1):
    ncol = len(header)
    wide = IEEE and key in IEEE_WIDE_TABS
    width_in = (TEXT_IN if wide else COL_IN) if IEEE else 6.5
    sep = 3 if IEEE and not wide else 6                      # \tabcolsep in pt, on each side of a column
    avail = width_in - ncol * 2 * sep / 72.27
    s = avail / sum(widths) if IEEE else min(1.0, avail / sum(widths))
    spec = "".join((r">{\raggedright\arraybackslash}" if j < left_cols else r">{\centering\arraybackslash}") +
                   f"p{{{widths[j] * s:.2f}in}}" for j in range(ncol))

    def cell(v, bold):
        if v.startswith("**"):
            v, bold = v[2:], True
        t = esc(v)
        return (r"\textbf{" + t + "}") if bold and t else t

    def row_tex(cells, bold):
        r = " & ".join(cell(v, bold) for v in cells)
        return ("{}" + r if r.startswith("[") else r) + r" \\"

    tenv = "table*" if wide else "table"
    out = [f"\n\\begin{{{tenv}}}[{'!t' if IEEE else 'htbp'}]", "  \\centering", "  \\caption{" + esc(caption) + "}",
           "  \\label{tab:" + key + "}", ("  \\footnotesize" if IEEE else "  \\small") + (r"\setlength{\tabcolsep}{3pt}" if sep == 3 else ""),
           "  \\begin{tabular}{" + spec + "}", "    \\toprule",
           "    " + row_tex(header, True), "    \\midrule"]
    out += ["    " + row_tex(r, i in bold_rows) for i, r in enumerate(rows)]
    out += ["    \\bottomrule", "  \\end{tabular}"]
    if note:
        out += ["  \\par\\smallskip\\footnotesize " + esc(note)]
    out += [f"\\end{{{tenv}}}"]
    L.append("\n".join(out))


# ---- abstract + keywords: re-run the builder's para() calls and capture their text ---------------------
CAP = []


def para(runs, *a, **k):
    CAP.append(runs if isinstance(runs, (list, tuple)) else [runs])
    return types.SimpleNamespace(paragraph_format=types.SimpleNamespace())


env = dict(c=c, F=F, T=T, E=E, h1=h1, h2=h2, h3=h3, text=text, bullets=bullets, eq=eq, figure=figure, B=B,
           table=table, para=para, WD_ALIGN_PARAGRAPH=types.SimpleNamespace(CENTER=0, LEFT=0, JUSTIFY=0))
a0 = SRC.index('para([("Abstract"')
a1 = SRC.index('h1("1  Introduction")')
exec(SRC[a0:a1], env)
abstract = runs_tex(CAP[1])
keywords = runs_tex(CAP[2]).replace(r"\textbf{Keywords }", "")
body_end = SRC.index('h1("References")')

# ---- IEEE: an 8-page version (references included) of the same text -----------------------------------------
# Whole statements of build_paper_arxiv.py are dropped (matched by their opening text), and the few sentences
# that point at a dropped figure/table are rewritten. The Word and arXiv versions keep everything.
IEEE_DROP = [
    'text("The rest of the paper is organised', 'text("Crop-then-Embed builds on four lines of work',
    'text("The improvements in this line of work', 'text("Foundation models are usually evaluated',
    'text("The query mechanism goes back', 'text("Shortcuts are hard to detect',
    'h2("2.5  Positioning of this work")', 'text(T("related") + " compares', 'table("related"',
    'text("Crop-then-Embed separates what is computed once', 'text("The design rests on two assumptions',
    'table("params"', 'figure("data"', 'table("mapping"', 'text("This section defines the data',
    'h2("4.3  Compared models")', 'text("All models are trained on the NIH training set and selected',
    'Frozen CNN and vision', 'figure("protocol"', 'table("settings"', 'figure("seeds"', 'figure("agreement"',
    'figure("crop"', 'text(F("attn_top")', 'figure("attn_top"', 'figure("shortcut"',
    # second round, to reach 8 pages
    'figure("nih_label"', 'table("data"', 'h2("3.1  Problem formulation")', 'text("Let $',
    'text(F("agreement")',
    # third round
    'h2("2.4  Lung cropping, generalisation and shortcuts")', 'text("Restricting the input to the lung field',
    'figure("vindr_label"', 'h2("6.1  Why the label-query head works")', 'text("The results support the view',
    'table("vindr"', 'table("encoder"',
    # the baselines in III-E already pose these questions
    'h2("4.2  Research questions")', 'text("The experiments are organised around five', 'bullets([[("RQ1',
]
IEEE_SUBS = [
    (r'"tests\. " \+ T\("params"\) \+ " breaks the 759,324 .*?need only 3,584\."',
     '"tests. The head has 759,324 trainable parameters (828,956 for CheXFound, where $D = 1024$)."'),
    (r' \(" \+ F\("data"\) \+ "a,b\)\. We use', '. We use'),
    (r'Hernia in 227 \(" \+ F\("data"\) \+ "b\)\."', 'Hernia in 227."'),
    (r'correspond to NIH findings \(" \+ T\("mapping"\) \+ "\)\. For eight', 'correspond to NIH findings. For eight'),
    (r'text\(F\("protocol"\) \+ " summarises the protocol\. For each finding', 'text("For each finding'),
    (r'T\("settings"\) \+ " lists the hyper-parameters\. None',
     '"The LQA head uses a learning rate of 5×10⁻⁴, weight decay 0.05, batch size 256 and at most 30 epochs; the '
     'MLP heads use 10⁻³ and the fine-tuned DenseNet-121 uses 10⁻⁴. None'),
    (r'text\(F\("seeds"\) \+ " shows every seed\. RAD-DINO', 'text("Across the three seeds, RAD-DINO'),
    (r'text\(F\("nih_label"\) \+ " breaks the comparison down by finding\. The LQA', 'text("Per finding, the LQA'),
    (r'T\("data"\) \+ " summarises the four sets\."', '""'),
    (r'text\("Per finding \(" \+ F\("vindr_label"\) \+ "\), the LQA', 'text("Per finding, the LQA'),
    (r'"This grid is coarse, .*?\(Section 6\.3\)\. ', '"'),
    (r' Because the cache does not depend on the labels, .*?\(Section 4\.5\)\.', ''),
    # fourth round
    (r'text\("Crops are used in three ways in the experiments: .*?resized to 224×224\. As Section 5\.5 shows',
     'text("As Section 5.5 shows'),
    (r'"\s*"Agreement between models is measured by the Spearman .*?findings\.', ''),
    (r',\s*"Future work: multi-layer tokens.*?bounding boxes\."', ''),
    (r'\s*\["CheXpert DenseNet \+ MLP \(full\+crop\)", "frozen", "head", "0\.711", "0\.705 to 0\.716"\],', ''),
    (r'\s*\["ImageNet DenseNet \+ MLP \(crop\)", "frozen", "head", "0\.747", "0\.742 to 0\.752"\],', ''),
    (r'\s*\["BiomedCLIP \+ MLP \(full\+crop\)", "frozen", "head", "0\.756", "0\.751 to 0\.761"\],', ''),
    (r'\s*\["RAD-DINO \+ MLP, CLS \(full\+crop\)", "frozen", "head", "0\.802", "0\.797 to 0\.807"\],', ''),
    (r'\s*\["DenseNet-121 fine-tuned \(crop\)", "trained", "all", "0\.807", "0\.803 to 0\.811"\],', ''),
    (r'\[2\.75, 0\.75, 0\.9, 0\.75, 1\.1\], bold_rows=\(9, 10, 11\)\)', '[2.75, 0.75, 0.9, 0.75, 1.1], bold_rows=(4, 5, 6))'),
    (r'(?<="0\.50"\]\],)\s*\[2\.5, 0\.8, 1\.4, 0\.8\]', ' [2.95, 0.7, 1.6, 0.85]'),
    (r' Two of these were .{0,250}?"Hernia\.', ''),
    # fifth round: these two tables repeat panels (b) and (c) of the results figure
    (r'\(" \+ T\("vindr"\) \+\s*" and " \+ F\("results"\) \+ "b\)', '(" + F("results") + "b)'),
    (r'CheXFound tokens \(" \+ T\("encoder"\) \+ "\)\.', 'CheXFound tokens (" + F("results") + "c).'),
    (r'"EVA-X-B " \+ c\("evax"\) \+ " ‡"', '"EVA-X-B " + c("evax") + " (split unconfirmed)"'),
    (r',\s*note="‡ The EVA-X paper describes.*?test_list\.txt\."', ''),
    (r'complementary \(" \+ F\("agreement"\) \+ "\): their', 'complementary: their'),
    (r'" \+ T\("crop"\) \+ " and " \+ F\("crop"\) \+ "\)\. For', '" + T("crop") + "). For'),
    (r'CheXFound head \(" \+\s*F\("shortcut"\) \+ "\), the', 'CheXFound head, the'),
]


def ieee_body(src):
    import ast
    keep = []
    for st in ast.parse(src).body:
        seg = ast.get_source_segment(src, st)
        if any(seg.startswith(d) or d in seg[:220] for d in IEEE_DROP):
            continue
        keep.append(seg)
    out = "\n".join(keep)
    for pat, rep in IEEE_SUBS:
        out, n = re.subn(pat, lambda m, r=rep: r, out, flags=re.S)
        assert n == 1, f"IEEE patch matched {n} times: {pat}"
    return out


exec(ieee_body(SRC[a1:body_end]) if IEEE else SRC[a1:body_end], env)
L[:] = [section_refs(x) for x in L]
# text that continues the sentence of an equation must not start a new (indented) paragraph
for _k in range(1, len(L)):
    if L[_k - 1].rstrip().endswith("\\end{equation}") and re.match(r"\s*[a-z]", L[_k]):
        L[_k - 1], L[_k] = L[_k - 1].rstrip(), L[_k].lstrip()
if IEEE:   # list only the references that the shorter text still cites
    _used = {k for grp in re.findall(r"\\cite\{([^}]+)\}", "\n".join(L) + abstract) for k in grp.split(",")}
    REFS = [r for r in REFS if r[0] in _used]
    _cited = [k for grp in re.findall(r"\\cite\{([^}]+)\}", "\n".join(L)) for k in grp.split(",")]
    REFS.sort(key=lambda r: _cited.index(r[0]))                 # numbered in the order of first citation

# ---- assemble main.tex -----------------------------------------------------------------------------------
title = esc(ns["TITLE"])
authors = " & ".join(r"\textbf{" + esc(n) + "}" for n, _ in ns["AUTHORS"]) + r" \\"
affil = "".join(" & ".join(esc(a) for _ in ns["AUTHORS"]) + r" \\" + "\n" for a in ns["AFFIL"])
mails = (" & ".join(r"\texttt{" + esc(m) + "}" for _, m in ns["AUTHORS"]) + r" \\"
         if any(m for _, m in ns["AUTHORS"]) else "")
bib = "\n".join(r"\bibitem{" + k + "} " + esc(r) for k, r in REFS)

tex = r"""%% Crop-then-Embed, arXiv-style preprint. Compile with pdfLaTeX (Overleaf default).
\documentclass[10pt]{article}
\usepackage[letterpaper,margin=1in,headsep=0.25in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath}
\usepackage{newtxtext,newtxmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage[font=small,labelsep=colon]{caption}
\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black]{hyperref}

\captionsetup[table]{position=top,skip=4pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5.5pt}
\setlist[itemize]{leftmargin=1.6em,itemsep=2pt,topsep=2pt}
\renewcommand{\arraystretch}{1.12}
\setcounter{secnumdepth}{2}

\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyhead[C]{\scshape A Preprint, """ + esc(ns["DATE"]) + r"""}
\fancyfoot[C]{\thepage}

\begin{document}
\thispagestyle{plain}

\begin{center}
  \rule{\linewidth}{2pt}\par\vspace{9pt}
  {\LARGE\bfseries """ + title + r"""\par}
  \vspace{6pt}\rule{\linewidth}{0.5pt}\par\vspace{14pt}
  \begin{tabular}{c@{\hspace{4em}}c}
    """ + authors + "\n    " + affil.replace("\n", "\n    ").rstrip() + "\n    " + mails + r"""
  \end{tabular}\par\vspace{8pt}
  {\small\textbf{""" + esc(ADVISOR_NAME) + r"""}\textsuperscript{*}, """ + esc(", ".join(ns["AFFIL"])) + r"""\par
  \textsuperscript{*}Corresponding author""" + (r": \texttt{" + esc(ADVISOR_MAIL) + "}" if ADVISOR_MAIL and not PUBLIC else "") + r"""\par}
\end{center}
\vspace{6pt}

\begin{abstract}
""" + abstract + r"""
\end{abstract}

\begin{center}
\begin{minipage}{0.85\linewidth}
\textbf{Keywords}\; """ + keywords + r"""
\end{minipage}
\end{center}
""" + "\n".join(L) + r"""

\begin{thebibliography}{99}
\setlength{\itemsep}{1pt}
\small
""" + bib + r"""
\end{thebibliography}

\end{document}
"""

if IEEE:     # IEEE conference layout: IEEEtran, author blocks, IEEEkeywords, no running header
    kw = re.sub(r"\s*\\ensuremath\{\\cdot\}\s*", ", ", keywords).strip()

    def author_block(name, mail=None, mark=""):
        lines = [r"\textit{International Bachelor's Program}", r"\textit{for Informatics}", r"\textit{Yuan Ze University}", "Taoyuan, Taiwan"]
        if mail:
            lines.append(esc(mail))
        return r"\IEEEauthorblockN{" + esc(name) + mark + "}\n\\IEEEauthorblockA{" + " \\\\\n".join(lines) + "}"

    blocks = [author_block(n, m) for n, m in ns["AUTHORS"]] + [
        author_block(ADVISOR_NAME, "" if PUBLIC else ADVISOR_MAIL, r"\textsuperscript{*}")]
    corr = (r"\thanks{\textsuperscript{*}Corresponding author: " + esc(ADVISOR_NAME) +
            (" (" + esc(ADVISOR_MAIL) + ")" if ADVISOR_MAIL and not PUBLIC else "") + ".}")
    tex = r"""%% Crop-then-Embed, two-column conference version (IEEEtran). Compile with pdfLaTeX (Overleaf default).
\documentclass[conference]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{cite}
\usepackage[hidelinks]{hyperref}
\renewcommand{\arraystretch}{1.08}

\begin{document}

\title{""" + title + corr + r"""}

\author{""" + "\n\\and\n".join(blocks) + r"""}

\maketitle

\begin{abstract}
""" + abstract + r"""
\end{abstract}

\begin{IEEEkeywords}
""" + kw + r"""
\end{IEEEkeywords}
""" + "\n".join(L) + r"""

\begin{thebibliography}{99}
""" + bib + r"""
\end{thebibliography}

\end{document}
"""

# ---- sanity checks: ASCII only, balanced braces/environments, every \ref and \cite resolvable ---------------
bad = sorted({ch for ch in tex if ord(ch) > 127})
assert not bad, f"non-ASCII characters left: {bad}"
assert "\x01" not in tex and "\x02" not in tex
depth = 0
for ch in re.sub(r"\\[{}]", "", tex):
    depth += (ch == "{") - (ch == "}")
    assert depth >= 0, "unbalanced }"
assert depth == 0, "unbalanced {"
for env_name in set(re.findall(r"\\begin\{(\w+)\}", tex)):
    assert tex.count(r"\begin{" + env_name + "}") == tex.count(r"\end{" + env_name + "}"), env_name
labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
assert refs <= labels, refs - labels
cites = {k for grp in re.findall(r"\\cite\{([^}]+)\}", tex) for k in grp.split(",")}
assert cites <= KEYS, cites - KEYS
assert "$$" not in tex

# ---- write an Overleaf-friendly project: one file per section, wrapped lines -----------------------------------
import textwrap  # noqa: E402


def wrap(block, width=100):
    out = []
    for line in block.split("\n"):
        if len(line) <= width + 10 or ("&" in line and line.rstrip().endswith("\\\\")):
            out.append(line)
            continue
        ind = re.match(r"\s*", line).group(0)
        sub = ind + ("    " if line.lstrip().startswith("\\item") else "")
        out.extend(textwrap.wrap(line.strip(), width, initial_indent=ind, subsequent_indent=sub,
                                 break_long_words=False, break_on_hyphens=False))
    return "\n".join(out)


def slug(t):
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")[:30]


os.makedirs(os.path.join(OUT, "sections"))
body = "\n".join(L)
chunks = [c for c in re.split(r"(?=\n\\section\{)", body) if c.strip()]
inputs = []
for i, chunk in enumerate(chunks, 1):
    sec_title = re.search(r"\\section\{([^}]*)\}", chunk).group(1)
    name = f"sections/{i:02d}_{slug(sec_title)}.tex"
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(wrap(chunk.strip("\n")) + "\n")
    inputs.append("\\input{" + name[:-4] + "}")
with open(os.path.join(OUT, "sections", "00_abstract.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write(wrap(abstract) + "\n")
with open(os.path.join(OUT, "references.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write("% References, numbered in the order listed. Cite with \\cite{key}.\n"
            "\\begin{thebibliography}{99}\n\\setlength{\\itemsep}{" + ("0pt" if IEEE else "1pt") + "}\n" + ("" if IEEE else "\\small\n")
            + "\n".join(wrap("\\bibitem{" + k + "} " + esc(r)) for k, r in REFS) + "\n\\end{thebibliography}\n")
a_st, a_en = tex.index("\\begin{abstract}"), tex.index("\\end{abstract}") + len("\\end{abstract}\n")
b_st = tex.index(body)
main = (tex[:a_st] + "\\begin{abstract}\n\\input{sections/00_abstract}\n\\end{abstract}\n" + tex[a_en:b_st]
        + "\n".join(inputs) + "\n\n\\input{references}\n\n\\end{document}\n")
with open(os.path.join(OUT, "main.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write(main)
README = r"""# Crop-then-Embed -- Overleaf project

Compile with **pdfLaTeX** (the Overleaf default): Menu -> Compiler -> pdfLaTeX, then Recompile.

| File | Content |
|---|---|
| `main.tex` | packages, page style, title block, authors, corresponding author, keywords; `\input`s the rest |
| `sections/00_abstract.tex` | abstract |
| `sections/01_...tex` to `07_...tex` | one file per section (Introduction ... Conclusion) |
| `references.tex` | bibliography (`\bibitem{key}`); cite with `\cite{key}` |
| `figures/` | all figures (400 dpi at printed size) |

Labels: figures `fig:<name>`, tables `tab:<name>`, equations `eq:<name>` -- e.g. `Figure~\ref{fig:attn14}`.
Our own results are set in bold in every comparison table (`\textbf{...}`).
House rules for this paper: no training time, no storage sizes, no cost/money.

Note: this project was exported from report/build_paper_arxiv.py. Once you edit it on Overleaf, Overleaf is the
master copy; the Word versions (YZU / arXiv .docx) are not updated automatically.
"""
with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write(README)
if ZIP:
    if os.path.exists(ZIP):
        os.remove(ZIP)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(OUT):
            for fn in files:
                p_ = os.path.join(root, fn)
                z.write(p_, os.path.relpath(p_, OUT).replace(os.sep, "/"))
if LOW_DPI:
    print("figures whose source has fewer than 400 dpi at this size:", LOW_DPI)
print(f"wrote {OUT}: main.tex + {len(chunks)} section files + abstract + references.tex, {len(FIGFILES)} figures, "
      f"{tex.count(chr(92) + 'begin{table}')} tables, {tex.count(chr(92) + 'begin{equation}')} equations, "
      f"{len(REFS)} references, {len(cites)} cited -> {ZIP}")
