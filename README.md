# Rolling-Origin Heat Risk

This repository contains a reproducibility package for a rolling-origin evaluation of climate-signal integration for short-horizon heat-related mortality early warning in US adults aged 65 years and older.

The public repository is intentionally limited to data snapshots, analysis code, derived tables, and figure-generation code. Manuscript drafts, submission files, audit notes, and local credentials are not part of this repository.

## Quick start

```bash
pip install -r requirements.txt
make reproduce
```

The command regenerates:

- `results/analysis/analysis_table.tsv`
- `results/benchmarks/*.tsv`, including primary forecast comparisons, nested ridge regularization selections, comparator sensitivity analyses, bootstrap sensitivity, and decision-cost tables
- `plots/publication/pdf/*` and `plots/publication/png/*`
- `docs/FIGURE_PROVENANCE.tsv`

## Included data snapshots

The repository includes compact public-data snapshots under `data/raw/`:

- `cdc_weekly_outcome.csv`: weekly aggregated ICD-10 X30 heat-related mortality outcome for adults aged 65 years and older.
- `noaa_daily_station.csv`: NOAA GHCN-D daily TMAX/TMIN records for six weather stations with fixed population weights.

Original public data sources and access notes are listed in `docs/DATA_MANIFEST.tsv`.

## Figure provenance

Figure-to-script mapping is listed in `docs/FIGURE_PROVENANCE.tsv`.

Current main figures:

- Figure 1: workflow and leakage-safe evaluation design
- Figure 2: primary paired MAE comparison
- Figure 3: one-week comparator sensitivity analyses
- Figure 4: decision-analytic expected cost
- Supplementary Figure S1: station weights
- Supplementary Figure S2: threshold sensitivity

## Repository layout

| Path | Contents |
|---|---|
| `scripts/pipeline/` | Fetch, preprocessing, analysis, and figure stages |
| `scripts/figures/` | Deterministic SVG generator for Figure 1 |
| `data/raw/` | Compact public-data snapshots used by the default reproduction path |
| `results/` | Derived analysis and benchmark tables |
| `plots/publication/` | Publication-ready figures in PDF/PNG/SVG formats |
| `docs/` | Data manifest, figure provenance, compute plan, and decision rules |

## Environment

Python 3.10 or later is recommended. Package versions used for the release are pinned in `requirements.txt`.

## License

MIT License. See `LICENSE`.
