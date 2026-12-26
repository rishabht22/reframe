# make          every number and table from results/, then the PDF
# make figures  every figure from results/ (same_start.pdf is drawn from a rendered episode, see scripts/figures/same_start.py)
.PHONY: all figures clean
all:
	cd .. && python scripts/paper_numbers.py
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
figures:
	cd .. && for f in luck law choice walk data; do python scripts/figures/$$f.py --spec configs/phase3/figures.json || exit 1; done
	cd .. && python scripts/figures/path.py --spec configs/phase3/figures.json --config configs/phase3/y7_rounds.json
clean:
	latexmk -C -outdir=build main.tex
