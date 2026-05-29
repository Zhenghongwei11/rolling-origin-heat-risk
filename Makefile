SHELL := /bin/zsh

.PHONY: reproduce fetch preprocess analysis figures

# Default reproduction uses included public data snapshots.
reproduce:
	./scripts/reproduce_one_click.sh

fetch:
	python3 scripts/pipeline/stage_fetch.py

preprocess:
	python3 scripts/pipeline/stage_preprocess.py

analysis:
	python3 scripts/pipeline/stage_analysis.py

figures:
	python3 scripts/pipeline/stage_figures.py
