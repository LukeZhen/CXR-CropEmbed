"""
Project summary + defense study guide, in English and Vietnamese (Word):

    python report/build_study_guide.py
      -> report/CropEmbed_StudyGuide_EN.docx, report/CropEmbed_StudyGuide_VI.docx

Content lives in study_guide_en.py / study_guide_vi.py as a list of blocks; this file only renders them.
Equations use the same LaTeX -> Word-math converter as the paper (paper_common.tex2omml).
"""
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paper_common import tex2omml  # noqa: E402

FIG = os.path.join(HERE, "figures")
NAVY, BLUE, GREY = RGBColor(0x1F, 0x3A, 0x68), RGBColor(0x2A, 0x78, 0xD6), RGBColor(0x55, 0x55, 0x55)
FONT = "Calibri"


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_fill)
    tcPr.append(sh)


def _runs(p, text, size=None, color=None, italic=False):
    """'**bold**' and '*italic*' markup inside a string; '$...$' becomes Word math."""
    for k, seg in enumerate(re.split(r"(\$[^$]+\$)", text)):
        if k % 2:
            p._p.append(tex2omml(seg[1:-1]))
            continue
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", seg):
            if not part:
                continue
            bold, ital = part.startswith("**"), (part.startswith("*") and not part.startswith("**"))
            r = p.add_run(part.strip("*") if (bold or ital) else part)
            r.bold = bold or None
            r.italic = (ital or italic) or None
            if size:
                r.font.size = Pt(size)
            if color is not None:
                r.font.color.rgb = color
    return p


def render(blocks, out_path, lang):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for name, size, color, before in (("Heading 1", 16, NAVY, 18), ("Heading 2", 13, BLUE, 12),
                                      ("Heading 3", 11.5, NAVY, 8)):
        h = doc.styles[name]
        h.font.name, h.font.size, h.font.bold, h.font.color.rgb = FONT, Pt(size), True, color
        h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(6)
        h.paragraph_format.keep_with_next = True
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(0.9)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run()
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        e = OxmlElement("w:fldChar" if kind else "w:instrText")
        if kind:
            e.set(qn("w:fldCharType"), kind)
        else:
            e.set(qn("xml:space"), "preserve")
            e.text = txt
        r._r.append(e)
    eq_n = [0]
    fig_n = [0]
    TEXT_W = 8.27 - 1.8

    for b in blocks:
        kind = b[0]
        if kind == "title":
            _, title, subtitle, lines = b
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(60)
            _runs(p, title, 24, NAVY).bold = True
            for r_ in p.runs:
                r_.bold = True
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _runs(p, subtitle, 14, BLUE)
            p.paragraph_format.space_after = Pt(30)
            for ln in lines:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(2)
                _runs(p, ln, 11.5, GREY)
        elif kind in ("h1", "h2", "h3"):
            doc.add_heading(b[1], level=int(kind[1]))
        elif kind == "p":
            _runs(doc.add_paragraph(), b[1]).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif kind == "bullets":
            for it in b[1]:
                p = doc.add_paragraph(style="List Bullet")
                p.paragraph_format.space_after = Pt(3)
                _runs(p, it)
        elif kind == "numbered":
            for it in b[1]:
                p = doc.add_paragraph(style="List Number")
                p.paragraph_format.space_after = Pt(3)
                _runs(p, it)
        elif kind == "eq":
            eq_n[0] += 1
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.tab_stops.add_tab_stop(Inches(TEXT_W / 2), alignment=1)
            pf.tab_stops.add_tab_stop(Inches(TEXT_W), alignment=2)
            pf.space_before, pf.space_after, pf.keep_with_next = Pt(4), Pt(4), True
            p.add_run("\t")
            p._p.append(tex2omml(b[1]))
            p.add_run(f"\t({eq_n[0]})")
        elif kind == "table":
            _, header, rows, widths = b[:4]
            bold_rows = b[4] if len(b) > 4 else ()
            t = doc.add_table(rows=len(rows) + 1, cols=len(header))
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            for j, col in enumerate(t.columns):
                col.width = Inches(widths[j])
            for i, row in enumerate([header] + rows):
                for j, val in enumerate(row):
                    c = t.cell(i, j)
                    c.width = Inches(widths[j])
                    p = c.paragraphs[0]
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.keep_with_next = i < len(rows)       # a short table never splits
                    _runs(p, val, 10, RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else None)
                    if i == 0 or (i - 1) in bold_rows:
                        for r_ in p.runs:
                            r_.bold = True
                    if i == 0:
                        _shade(c, "1F3A68")
                    elif (i - 1) in bold_rows:
                        _shade(c, "E8EEF8")
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif kind == "fig":
            _, path, width, caption = b
            fig_n[0] += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(os.path.join(FIG, path), width=Inches(width))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _runs(cap, ("Figure" if lang == "en" else "Hình") + f" {fig_n[0]}. {caption}", 9.5, GREY, italic=True)
        elif kind == "box":
            _, title, body = b
            t = doc.add_table(rows=1, cols=1)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            c = t.cell(0, 0)
            c.width = Inches(TEXT_W)
            _shade(c, "EEF3FA")
            p = c.paragraphs[0]
            _runs(p, title, 11, NAVY)
            for r_ in p.runs:
                r_.bold = True
            p.paragraph_format.keep_with_next = True
            items = body if isinstance(body, list) else [body]
            for k, para in enumerate(items):
                q = c.add_paragraph()
                q.paragraph_format.space_after = Pt(3)
                q.paragraph_format.keep_with_next = k < len(items) - 1
                _runs(q, para, 10.5)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif kind == "qa":
            for i, (q, a) in enumerate(b[1], 1):
                p = doc.add_paragraph()
                p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(6), Pt(2)
                p.paragraph_format.keep_with_next = True
                _runs(p, f"Q{i}. {q}", color=NAVY)
                for r_ in p.runs:
                    r_.bold = True
                for para in (a if isinstance(a, list) else [a]):
                    ap = doc.add_paragraph()
                    ap.paragraph_format.left_indent = Inches(0.3)
                    ap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    _runs(ap, para)
        elif kind == "pagebreak":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        else:
            raise ValueError(kind)
    doc.save(out_path)
    print("wrote", out_path, "| figures", fig_n[0], "| equations", eq_n[0])


if __name__ == "__main__":
    import study_guide_en
    import study_guide_vi
    render(study_guide_en.BLOCKS, os.path.join(HERE, "CropEmbed_StudyGuide_EN.docx"), "en")
    render(study_guide_vi.BLOCKS, os.path.join(HERE, "CropEmbed_StudyGuide_VI.docx"), "vi")
