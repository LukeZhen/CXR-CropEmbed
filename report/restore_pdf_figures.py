"""
Word downsamples pictures to 200 dpi when it exports a PDF. Put the 400 dpi figures (report/overleaf/figures, written
by make_overleaf.py arxiv) back into the exported file.

    python report/restore_pdf_figures.py <exported.pdf> <output.pdf>
"""
import glob
import os
import re
import sys

import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "build_paper_arxiv.py"), encoding="utf-8").read()
FIGS = re.findall(r'"(\w+)"', src[src.index("FIGS = ["):src.index("]", src.index("FIGS = ["))])
doc = pymupdf.open(sys.argv[1])


def reading_order(page):                                   # full-width pictures by height, narrow ones column by column
    mid = page.rect.width / 2
    return lambda i: (i["bbox"][0] > mid, i["bbox"][1])


items = [(p, im) for p in doc for im in sorted(p.get_image_info(xrefs=True), key=reading_order(p))]
items = items[len(items) - len(FIGS):]                     # the YZU cover starts with the university logo
for key, (page, im) in zip(FIGS, items):
    path = glob.glob(os.path.join(HERE, "overleaf", "figures", key + ".*"))[0]
    pix = pymupdf.Pixmap(path)
    x0, y0, x1, y1 = im["bbox"]
    if pix.width / (x1 - x0) * 72 < 396:                   # printed wider here than in the arXiv layout: use the source
        path = os.path.join(HERE, "figures", re.search(rf'figure\("{key}", "([^"]+)"', src).group(1))
        pix = pymupdf.Pixmap(path)
    assert abs((x1 - x0) / (y1 - y0) / (pix.width / pix.height) - 1) < 0.02, f"{key}: wrong picture"
    page.replace_image(im["xref"], filename=path)
    print(f"{key:12s} p{page.number + 1:<3d}{im['width'] / (x1 - x0) * 72:5.0f} -> {pix.width / (x1 - x0) * 72:4.0f} dpi")
doc.save(sys.argv[2], garbage=4, deflate=True, deflate_images=True, use_objstms=True)
