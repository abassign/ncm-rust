# LaTeX version of the technical report

`ncm-rust.tex` is the arXiv/workshop-style version of
[`../PAPER.md`](../PAPER.md): 4 pages, A4, 9.5 pt, three figures and three
tables.  `ncm-rust.pdf` is the built PDF.

```bash
make -C ../.. report      # regenerate the SVG figures (Rust) + PNG/PDF copies
make                      # build the PDF (needs pdflatex)
```

LaTeX is only needed to rebuild the PDF; the engine, the tests and the figures
have no LaTeX/Python dependency.  The figures in `figs/` are vector PDFs
converted from `../figs/*.svg` with `rsvg-convert -f pdf`.
