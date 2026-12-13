# Weekly heat mortality and outreach in the U.S. South and West

How should a health department choose weeks for additional outreach to older adults when heat alerts are frequent and staff time is limited? This study compares three ways to prioritize weeks in the U.S. Census South and contiguous West. All three use National Weather Service alerts. Two also use a forecast temperature anomaly or a forecast-based mortality score.

Across 176 region-weeks in 2022–2025, alerts covered 12 of 14 high-mortality episode starts. Each entry gives **episode starts captured / weeks selected**. Each region has its own seasonal limit.

| Seasonal cap | Alerts alone | Alerts + temperature | Alerts + mortality |
| --- | --- | --- | --- |
| Three weeks | 6 / 19 | 6 / 18 | 8 / 20 |
| Two weeks | 6 / 14 | 3 / 10 | 6 / 13 |

The original two-rule analysis held out 2025. The exploratory comparison with temperature was developed after the 2025 outcomes were known. Differences in weeks selected matter when interpreting the number of starts captured.

When thresholds were calibrated for five weeks per prior season with a hard limit of three, all three rules selected 24 weeks. The mortality rule captured nine starts and selected eight lower-mortality weeks. Alerts alone captured eight starts and selected six lower-mortality weeks. This post hoc comparison concerns the timing of simulated outreach. It cannot establish that outreach prevents deaths.

## Reproduce the analysis

From the repository root, using Python 3.13:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output run
```

The script refits the mortality models, compares the three outreach rules, checks 18 result tables, and generates both figures in PNG, PDF, TIFF and EPS formats. It uses the aggregated mortality, temperature, and alert inputs in [data](data/). It runs offline once the dependencies are installed. Suppressed mortality counts are represented by a suppression flag and a blank count.

- [Analysis code](scripts/pipeline/) and [figure code](scripts/figures/)
- [Result tables](results/tables/) and [figures](results/figures/)
- [Data sources](docs/data_sources.tsv), [decision rules](docs/decision_rules.md), [input checksums](docs/DATA_MANIFEST.tsv), [table sources](docs/output_sources.tsv), and [figure sources](docs/FIGURE_PROVENANCE.tsv)

## Outreach results

The [summary](results/tables/outreach_rule_summary.tsv) gives the totals by region and period. The [weekly decisions](results/tables/outreach_rule_decisions.tsv) show how each rule applied its threshold and cap. The [paired comparisons](results/tables/outreach_rule_pairs.tsv) show which weeks and starts the rules shared. The [missed starts](results/tables/outreach_missed_starts.tsv) identify the reasons each rule passed over an episode start. The [threshold analysis](results/tables/threshold_summary.tsv) varies the seasonal limit, treatment of ties and calibration target. The [weekly ledger](results/tables/threshold_decisions.tsv) and [paired starts](results/tables/threshold_pairs.tsv) show how these choices affect timing and selections.

## Archive contents

The release includes the analysis code, aggregate inputs, provenance records, tabulated results and two figure previews. Restricted source exports, individual records, submission files and credentials are excluded. The release ZIP and its SHA-256 checksum are available under [Releases](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases).

## Archived versions

Version 1.4.0 adds three-rule sensitivity analyses and figures. It uses consistent numerical precision for a tied population share in the six-week analysis, as described in [Decision rules](docs/decision_rules.md). The two- and three-week primary comparison data are unchanged.

[Version 1.3.0](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.3.0) introduced the three-rule comparison ([Zenodo DOI 10.5281/zenodo.25142934](https://doi.org/10.5281/zenodo.25142934)).

The [v1.2.0 release](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.2.0) contains the original two-rule regional analysis ([Zenodo DOI 10.5281/zenodo.24648653](https://doi.org/10.5281/zenodo.24648653)). The [v1.1.0 release](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.1.0) contains the national weekly benchmark and its validation materials. The [v1.0.5 release](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/releases/tag/v1.0.5) contains the earlier rolling-origin analysis.
