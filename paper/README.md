# Paper source

LaTeX source of the paper, in two layouts. Both compile with **pdfLaTeX** (TeX Live / MiKTeX / Overleaf).

| Folder | Layout | PDF |
|---|---|---|
| [`ieee/`](ieee/) | 8-page conference paper, two columns (`IEEEtran`) | [`CropEmbed_conference.pdf`](CropEmbed_conference.pdf) |
| [`arxiv/`](arxiv/) | full preprint, one column, all figures and tables | [`CropEmbed_preprint.pdf`](CropEmbed_preprint.pdf) |

Each folder is a self-contained project: `main.tex` (preamble, title, authors) `\input`s
`sections/00_abstract.tex` … `07_conclusion.tex` and `references.tex`; the figures are in `figures/`.

## Compile

```bash
cd paper/ieee            # or paper/arxiv
latexmk -pdf main.tex    # or: pdflatex main.tex && pdflatex main.tex
# or with Tectonic (downloads packages on demand):
tectonic main.tex
```

**Overleaf:** zip one folder (e.g. `ieee/`), then *New Project → Upload Project*.

Every push that changes `paper/` is also compiled by GitHub Actions
([`.github/workflows/paper.yml`](../.github/workflows/paper.yml)); the PDFs are attached to the run as artifacts.

## Regenerate from the build script

The LaTeX is generated from `report/build_paper_arxiv.py`, the single source of the paper text, tables and
numbers, so the Word and LaTeX versions cannot drift apart:

```bash
python report/make_overleaf.py ieee public    # -> paper/ieee/
python report/make_overleaf.py arxiv public   # -> paper/arxiv/
```

The public build omits the authors' e-mail addresses.
