# Weekly heat mortality and outreach in the U.S. South and West

How should a health department choose weeks for additional outreach to older adults when heat alerts are frequent and staff time is limited? This study compares three ways to prioritize weeks in the U.S. Census South and contiguous West. All three use National Weather Service alerts. Two also use a forecast temperature anomaly or a forecast-based mortality score.

Across 176 region-weeks in 2022–2025, alerts covered 12 of 14 high-mortality episode starts. The table shows **episode starts captured / weeks selected**. Caps apply separately to each region and season.

| Seasonal cap | Alerts alone | Alerts + temperature | Alerts + mortality |
| --- | --- | --- | --- |
| Three weeks | 6 / 19 | 6 / 18 | 8 / 20 |
| Two weeks | 6 / 14 | 3 / 10 | 6 / 13 |

The original two-rule analysis held out 2025. The exploratory comparison with temperature was developed after the 2025 outcomes were known. Differences in weeks selected matter when interpreting the number of starts captured.

## Reproduce the analysis

From the repository root, using Python 3.13:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output run
```

The script refits the mortality models, compares the three outreach rules, checks 15 result tables, and generates two PDF figures. It uses the aggregated mortality, temperature, and alert inputs in [data](data/). It runs offline once the dependencies are installed. A test run on a laptop took about one minute and used about 210 MB of memory. Allow 10 MB for outputs in addition to the Python environment. Suppressed mortality counts are represented by a suppression flag and a blank count.

- [Analysis code](scripts/pipeline/) and [figure code](scripts/figures/)
- [Result tables](results/tables/) and [figures](results/figures/)
- [Data sources](docs/data_sources.tsv), [decision rules](docs/decision_rules.md), [input checksums](docs/DATA_MANIFEST.tsv), [table sources](docs/output_sources.tsv), and [figure sources](docs/FIGURE_PROVENANCE.tsv)

## Outreach results

The [summary](results/tables/outreach_rule_summary.tsv) gives the totals by region and period. The [weekly decisions](results/tables/outreach_rule_decisions.tsv) show how each rule applied its threshold and cap. The [paired comparisons](results/tables/outreach_rule_pairs.tsv) show which weeks and starts the rules shared. The [missed starts](results/tables/outreach_missed_starts.tsv) identify the reasons each rule passed over an episode start. The figures show the original two-rule comparison.

## Archived versions

[Version 1.3.0](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.3.0) includes the three-rule comparison.

The [v1.2.0 release](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.2.0) contains the original two-rule regional analysis ([Zenodo DOI 10.5281/zenodo.24648653](https://doi.org/10.5281/zenodo.24648653)). The [v1.1.0 release](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.1.0) contains the national weekly benchmark and its validation materials. The [v1.0.5 release](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.0.5) contains the earlier rolling-origin analysis.
