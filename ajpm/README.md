# Weekly heat mortality alerts and outreach

This package reproduces the three main tables and the 2026 prediction-only check for the study of U.S. adults aged 65 years or older. The national analysis uses CDC MMWR weeks 18–39 and ICD-10 X30 as the underlying cause. The South and West analysis uses any mention of X30 or T67.0–T67.9. It compares archived heat products, regional weather models, and two simulated outreach rules capped at three weeks per region and season.

## Reproduce the results

Extract the archive and enter the `ajpm` directory. The run uses the included input tables and takes less than one minute with Python 3.13 and the versions in `requirements.txt`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py
python -B -m unittest discover -s tests
```

`reproduce.py` fits the national benchmark, reapplies the held-out 2025 protocol, refits the regional models, and replays the outreach decisions with and without 2021 calibration. It compares the results to the archived tables. It also recomputes the outcome-free 2026 scores and decisions. `FILELIST.tsv` records the byte count and SHA-256 of each data, code, and verification file. `VERIFICATION.txt` records the software versions and checks used for this release.

| Study result | Archived output |
| --- | --- |
| Table 1, 2021–2024 national comparison | `results/ajpm/benchmark_summary.tsv`, the `observed_weather` rows with a one-week horizon |
| Table 2, held-out 2025 national comparison | `results/ajpm/validation_2025/summary.tsv` |
| Table 2, 2022–2024 regional model and NWS comparison | `results/ajpm_regional/as_issued/nws_paired_summary.tsv`, the pooled South and West rows |
| Table 3, 2022–2024 outreach comparison using 2021 for initial calibration | `results/ajpm_regional/budget_matched_outreach_2021_calibration/summary.tsv`, the pooled `extended_2022_2024` row |
| 2026 outcome-free prediction and decision check | `results/ajpm_regional/budget_matched_outreach/prediction_2026/frozen_decisions.tsv` |

The national observed-weather rule detected 13 of 24 high-mortality weeks in development, compared with 9 for the seasonal rule. In the held-out 2025 season, it captured 0 of 2 starts, compared with 1 for the season-and-trend rule. In the historical outreach comparison, each rule selected 17 weeks and captured 6 of 10 starts. Each captured one start the other missed. The 2026 files contain forecasts and decisions for 44 region-weeks. Mortality evaluation for that season awaits the planned data release.

## Data and provenance

`DATA_SOURCES.tsv` gives the filters, public source URLs and analyzed extracts. The national models are refit from normalized aggregate outcomes and the archived NOAA station data. The regional models are refit from the released aggregate model panel. The NWS coverage comparison and policy replay begin with the archived regional coverage and notice ledgers. They use the original coverage and mortality-score ranks at the weekly decision cutoff.

The `scripts/pipeline` files preserve the analysis implementations and source readers. The optional acquisition dependencies are in `requirements-acquisition.txt`. The original hashes are preserved in the study manifests. Upstream acquisition requires the original death-data queries and the date-effective geographic inputs. Public releases of provisional mortality data can revise historical counts. Raw CDC queries and internal protocol design documents appear only through their recorded fingerprints in this package. The offline command uses the released inputs and writes no files over the archive.

The MIT license applies to the analysis software. Source data remain subject to the terms of their respective providers.
