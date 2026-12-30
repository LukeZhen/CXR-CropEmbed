# Crop-then-Embed -- Overleaf project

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
