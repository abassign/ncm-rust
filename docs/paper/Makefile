# Build the LaTeX report.  Needs pdflatex (TeX Live) and, for the figures,
# `make -C ../.. report` (cargo) + rsvg-convert.
#
#   make            # PDF
#   make clean
PDF = ncm-rust.pdf

all: $(PDF)

$(PDF): ncm-rust.tex figs/fig1-relative-time.pdf figs/fig2-block-phases.pdf figs/fig3-footprint.pdf
	pdflatex -interaction=nonstopmode ncm-rust.tex >/dev/null
	pdflatex -interaction=nonstopmode ncm-rust.tex >/dev/null
	@echo "built $(PDF)"

clean:
	rm -f *.aux *.log *.out *.toc

distclean: clean
	rm -f $(PDF)

.PHONY: all clean distclean
