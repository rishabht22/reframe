# Everything in the paper that is computed comes from ../results. Frames need the simulator (scripts/render_frames.py) and are committed.
PY ?= python
export PYTHONPATH := $(abspath ..)

all: main.pdf

../results/summary.json: ../results/main.jsonl.gz ../results/scores.json $(wildcard ../results/online.jsonl.gz ../results/extra.json ../results/grasps.json) ../reframe/steer/analysis.py
	$(PY) ../scripts/analyze.py

numbers.tex: ../results/summary.json ../scripts/make_tables.py
	$(PY) ../scripts/make_tables.py

figures/teaser.pdf: ../results/summary.json ../scripts/make_figures.py
	$(PY) ../scripts/make_figures.py

figures/method.pdf: figures/method.tex
	cd figures && pdflatex -interaction=nonstopmode -halt-on-error method.tex > /dev/null && rm -f method.aux method.log

main.pdf: main.tex references.bib numbers.tex figures/teaser.pdf figures/method.pdf $(wildcard sections/*.tex)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex

.PHONY: all clean
