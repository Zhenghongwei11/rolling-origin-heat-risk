# Weekly heat outreach for older adults in the U.S. South and West

When an agency can mobilize only a few times each summer, which weeks should it choose? This retrospective analysis compares three scores based on heat alert reach, forecast temperature and predicted mortality with a simpler policy of taking the first warnings of the season. Each policy faces the same limit per region and season.

The calendar starts at Sunday midnight in each populated block's time zone. Alert information is fixed at 21:00 UTC Saturday. The local calendar and first-warning comparison were examined after outcomes were available. The [earlier analysis](https://github.com/Zhenghongwei11/rolling-origin-heat-risk/tree/v1.4.0) used UTC weeks.

## Reproduce the results

Use Python 3.13 in a virtual environment. From the repository root run

~~~sh
python3 -m pip install -r requirements.txt
python3 reproduce.py
~~~

After installation this runs offline. It verifies checksums, fits the regional models anew, applies each policy in chronological order, checks all 11 tabular outputs against the reference results and draws Figures 1 and 2 in EPS and PNG. Results go to run/ by default. To use a different destination, pass --output followed by the directory name.

## Data and methods

- [Data sources and eligibility](docs/data_sources.tsv) and [input checksums](docs/DATA_MANIFEST.tsv)
- [Data preparation](docs/inputs.md) and [decision rules](docs/decision_rules.md)
- [Table sources](docs/output_sources.tsv) and [figure sources](docs/FIGURE_PROVENANCE.tsv)

The reproducible analysis begins with regional weekly counts, temperatures and alert coverage. Reconstructing coverage from original bulletins and Census blocks requires additional source files. CDC WONDER use and suppression conditions apply to mortality data. Suppressed cells are blank. The software license applies to code.

The evaluation spans weeks 18–39 of 2022–2025. The 2021 season provides initial calibration. Counts for 2025 are provisional. A selected week represents a simulated decision. The data do not measure services delivered or deaths prevented.
