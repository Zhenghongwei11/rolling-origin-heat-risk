# Rolling-Origin Heat Risk (Reproducibility Package)

This repository provides code, data snapshots, derived tables, and publication figures to reproduce the **analysis and figure-generation pipeline** for a rolling-origin evaluation of climate-signal integration for short-horizon heat–mortality early warning in older adults.

Scope note: this repo is intentionally limited to **data processing, analysis, and figure generation** (no manuscript drafting or submission materials).

## Quick start (one command)

```bash
pip install -r requirements.txt
make reproduce
```

This regenerates:
- `results/analysis/analysis_table.tsv`
- `results/benchmarks/*.tsv` (including paired MAE comparisons and decision-utility tables)
- `plots/publication/{pdf,png,svg}/*`
- `docs/FIGURE_PROVENANCE.tsv` (updated)

## Data

Included snapshot inputs (small, reviewer-friendly):
- `data/raw/noaa_daily_station.csv` (NOAA daily TMAX/TMIN for six stations, with weights/labels)
- `data/raw/cdc_weekly_outcome.csv` (weekly aggregated ICD-10 X30 outcome for age ≥65 years)

Original sources are listed in `docs/DATA_MANIFEST.tsv`. Re-fetching is optional via `make fetch` (may require interactive CDC WONDER export depending on access constraints).

## Reproducing figures from anchor tables

Figure-to-script mapping is in `docs/FIGURE_PROVENANCE.tsv`.

## Environment

- Python ≥ 3.10 recommended
- Install: `pip install -r requirements.txt`

## License

MIT License — see `LICENSE`.

