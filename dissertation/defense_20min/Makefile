# TeX Live / MacTeX, or the standard per-user TinyTeX installation.
ifeq ($(shell command -v xelatex),)
tinytex_engine := $(firstword $(wildcard $(HOME)/.TinyTeX/bin/*/xelatex))
ifneq ($(tinytex_engine),)
export PATH := $(dir $(tinytex_engine)):$(PATH)
endif
endif

.PHONY: pdf
pdf:
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error -outdir=.build -jobname=defense main.tex
	cp .build/defense.pdf defense.pdf
