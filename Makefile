SHELL := /bin/zsh

.PHONY: reproduce preprocess analysis figures fetch

# Reviewer-facing default: uses included data/raw snapshots.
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

