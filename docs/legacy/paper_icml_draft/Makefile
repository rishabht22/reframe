STYLE_URL := https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip
STYLE_SHA256 := d0160e57f2814c65bbe5cf6ac2acfb001e4a3abc0b3061f16e00c5ce76823905
BUILD := $(CURDIR)/build

.PHONY: all
all: $(BUILD)/icml2027/icml2027.sty
	TEXINPUTS="$(BUILD)/icml2027:" BSTINPUTS="$(BUILD)/icml2027:" \
		latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$(BUILD)" -jobname=reframe main.tex

$(BUILD)/icml2027/icml2027.sty:
	mkdir -p "$(BUILD)"
	curl --fail --location --silent --show-error "$(STYLE_URL)" -o "$(BUILD)/icml2027.zip"
	printf '%s  %s\n' "$(STYLE_SHA256)" "$(BUILD)/icml2027.zip" | sha256sum --check
	unzip -o "$(BUILD)/icml2027.zip" 'icml2027/*.sty' 'icml2027/*.bst' -d "$(BUILD)"
