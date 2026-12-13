# Weekly heat outreach decisions

## Evaluation calendar

The South and contiguous West each contribute 22 weeks per season (MMWR weeks 18–39). At 21:00 UTC on Saturday, the decision concerns the following Sunday through Saturday. An eligible advisory or warning must already have been issued and be scheduled to overlap that week. Its footprint must cover at least one resident aged 65 or older.

A high-mortality week reaches the regional 90th percentile of eligible historical weekly death counts. An episode starts when a high week follows a below-threshold week in the same season. The first week has no preceding in-season observation. Training allows nine months for mortality reporting. The forecast correction uses earlier forecast seasons. The mortality score is predicted deaths divided by the regional threshold.

## Outreach rules

Rank each variable against eligible weeks in earlier seasons of the same region, starting in 2021. Its percentile is the fraction strictly below the current value plus half the fraction tied. A warning receives a base score of 4 and an advisory alone receives 2. Add one of the following quantities.

- **Alert only** uses the percentile of the share of older residents covered.
- **Alert plus temperature** averages the reach percentile and the percentile of the forecast temperature anomaly. The anomaly subtracts the mean observed weekly maximum temperature for the same region and MMWR week in eligible training years from the forecast used for mortality prediction.
- **Alert plus mortality** averages the reach and mortality score percentiles.

For a seasonal cap of c weeks and K prior seasons, the threshold is the (cK + 1)th highest historical candidate score. Select qualifying weeks chronologically until the region reaches its cap. Scores tied at the threshold do not qualify. If the historical pool contains at most cK weeks, all eligible weeks qualify. This fallback was unnecessary for every scenario evaluated here.

## Comparisons

The original alert-only and mortality rules use caps of one through six weeks. The original analysis reports Wilson intervals for proportions and two-sided exact McNemar tests for paired episode starts. Its 2025 season was a retrospective temporal holdout.

The exploratory comparison added the temperature rule after 2025 outcomes were known. For three and two weeks per region and season, the tables report captured starts, continuing high-mortality weeks, lower-mortality weeks, actual selections, and paired differences. Each selection represents one simulated week of additional outreach. The records do not measure staff hours, delivered services, or deaths prevented.

The missed-start table records alert eligibility, threshold status, and capacity separately. The reason column checks for missing inputs, no alert, a score below or tied at the cutoff, and exhausted capacity, in that order.

## Threshold sensitivity

The three-rule sensitivity analysis uses integer scores in units of 1/(4N), where N is the number of earlier candidate weeks in the region. This preserves exact midrank ties. The weekly ledger reports scores and cutoffs on their original scale. Each scenario is identified by three fields.

- **cap** limits how many weeks can be selected in a region and season.
- **target** sets the calibration quota to target × K weeks over K prior seasons. The primary scenarios set target equal to cap for caps 1–6. The post hoc analysis also sets target to 4 or 5 while keeping cap at 3.
- **inclusive** allows equality at the same cutoff when true. The post hoc two- and three-week analyses use this option. An additional six-week comparison documents the numerical tie described below.

In the pooled results, lower-mortality weeks plus high-mortality weeks equal all selected weeks. High-mortality weeks include both episode starts and subsequent weeks. Positive predictive value is the percentage of selected weeks with high mortality. The two-sided exact McNemar test uses paired episode starts. Its calculation does not account for dependence across weeks within a season.

## Numerical precision in the six-week analysis

South week 21 in 2022 and South week 23 in 2021 had identical population reach. Earlier releases read the 2021 share at different precision when varying the cap. The strict comparison now preserves equality, skips week 21 and selects week 28. The pooled alert-only count at six weeks changes from 27 to 28 high-mortality weeks among 44 selections. Eight episode starts are captured either way. The two- and three-week comparisons remain unchanged.
