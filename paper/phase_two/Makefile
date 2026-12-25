.PHONY: all clean
all:
	python ../../scripts/make_numbers.py
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
clean:
	latexmk -C -outdir=build main.tex
