# Weekly heat mortality and outreach in the U.S. South and West

This study evaluates whether a weather-based mortality forecast changes which weeks are selected for heat outreach to adults aged 65 or older. It compares two rules that use National Weather Service alerts, with and without a forecast-based mortality score. The evaluation covers 176 region-weeks in 2022–2025. The 2025 season is a temporal holdout.

## Reproduce the analysis

From the repository root, using Python 3.13:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output run
```

The script refits the mortality models, replays both outreach rules, checks 11 result tables, and generates two PDF figures. It uses the aggregated mortality, temperature, and alert inputs in [data](data/). It runs offline once the dependencies are installed. Suppressed mortality counts are represented by a suppression flag and a blank count.

- [Analysis code](scripts/pipeline/) and [figure code](scripts/figures/)
- [Result tables](results/tables/) and [figures](results/figures/)
- [Data sources](docs/data_sources.tsv), [decision rules](docs/decision_rules.md), and [figure and table sources](docs/output_sources.tsv)

## Archived versions

The [v1.2.0 release](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.2.0) is the archived version of the regional analysis ([Zenodo DOI 10.5281/zenodo.24648653](https://doi.org/10.5281/zenodo.24648653)). The [v1.1.0 release](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.1.0) contains the national weekly benchmark and its validation materials. The [v1.0.5 release](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.0.5) contains the earlier rolling-origin analysis.
