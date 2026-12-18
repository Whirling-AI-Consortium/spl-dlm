PYTHON ?= python
LATEX  ?= pdflatex
BIBTEX ?= bibtex

.PHONY: all figures pdf clean distclean

all: figures pdf

figures:
	$(PYTHON) scripts/plot_fig1_arch.py
	$(PYTHON) scripts/plot_fig2_extrap_sys.py

pdf: main.tex references.bib figures/fig1_architecture.pdf figures/fig2_extrap_sys.pdf
	$(LATEX) -interaction=nonstopmode main.tex
	$(BIBTEX) main
	$(LATEX) -interaction=nonstopmode main.tex
	$(LATEX) -interaction=nonstopmode main.tex

clean:
	rm -f *.aux *.bbl *.blg *.fdb_latexmk *.fls *.log *.out *.synctex.gz *.toc

distclean: clean
	rm -f main.pdf
