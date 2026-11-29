# Regional heat mortality and outreach, 2022–2025

This release evaluates whether a forecast-based heat mortality score changes the weeks selected for simulated outreach among adults aged 65 years or older in the contiguous U.S. South and West. It compares two rules applied within National Weather Service (NWS) coverage, using alert severity and population reach with and without the mortality score. The evaluation covers 176 region-weeks, including a 2025 temporal holdout calibrated with earlier seasons.

## Reproduce

Use Python 3.13. Run these commands from this directory:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py --output run
```

The run refits the rolling-origin models, reconstructs weekly severity from the published NWS notice ledger, replays both outreach rules, and compares eleven tables with the archived results. It repeats the cap and W92 sensitivity analyses and recomputes regional ascertainability and sentinel-state summaries. It also writes both figures as vector PDFs. The analysis requires no network access after dependency installation and takes roughly one to two minutes on a laptop. The tables in `results/` and figures in `plots/` are the publication results. `SHA256SUMS` records the contents of this directory as released.

## Data and provenance

[DATA_MANIFEST.tsv](DATA_MANIFEST.tsv) lists the public sources and analysis extracts. The input tables contain only regional or state-level aggregates. Suppressed mortality counts remain blank with a suppression flag. The offline calculation begins with normalized weekly mortality and weather tables, derived NWS population coverage and archived alert ledgers, and the 2021 calibration scores. Original CDC WONDER exports and gridded weather and population files are retrieved separately from the providers listed in the manifest. The earlier [national benchmark](../README.md) remains available with its own code and inputs.

[FIGURE_PROVENANCE.tsv](FIGURE_PROVENANCE.tsv) identifies the tables underlying the two figures and the main and supplementary analyses. [DECISION_RULES.md](DECISION_RULES.md) specifies the cutoff, eligibility rules, and seasonal budget. The application is a historical replay.
