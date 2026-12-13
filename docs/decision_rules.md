# Weekly heat outreach decisions

## Evaluation calendar

The South and contiguous West each contribute 22 weeks per season (MMWR weeks 18–39). At 21:00 UTC on Saturday, the decision concerns the following Sunday through Saturday. An eligible advisory or warning must already have been issued and be scheduled to overlap that week. Its footprint must cover at least one resident aged 65 or older.

A high-mortality week reaches the regional 90th percentile of eligible historical weekly death counts. An episode starts when a high week follows a below-threshold week in the same season. The first week has no preceding in-season observation. Training allows nine months for mortality reporting. The forecast correction uses earlier forecast seasons. The mortality score is predicted deaths divided by the regional threshold.

## Outreach rules

Rank each variable against eligible weeks in earlier seasons of the same region, starting in 2021. Its percentile is the fraction strictly below the current value plus half the fraction tied. A warning receives a base score of 4 and an advisory alone receives 2. Add one of the following quantities.

- **Alert only** uses the percentile of the share of older residents covered.
- **Alert plus temperature** averages the reach percentile and the percentile of the forecast temperature anomaly. The anomaly subtracts the mean observed weekly maximum temperature for the same region and MMWR week in eligible training years from the forecast used for mortality prediction.
- **Alert plus mortality** averages the reach and mortality score percentiles.

For a seasonal cap of c weeks and K prior seasons, the threshold is the (cK + 1)th highest historical candidate score. Select qualifying weeks chronologically until the region reaches its cap. Scores tied at the threshold do not qualify. If the historical pool contains at most cK weeks, all eligible weeks qualify. This fallback was unnecessary at the two caps in the three-rule comparison.

## Comparisons

The original alert-only and mortality rules use caps of one through six weeks. The original analysis reports Wilson intervals for proportions and two-sided exact McNemar tests for paired episode starts. Its 2025 season was a retrospective temporal holdout.

The exploratory comparison added the temperature rule after 2025 outcomes were known. For three and two weeks per region and season, the tables report captured starts, continuing high-mortality weeks, lower-mortality weeks, actual selections, and paired differences. Each selection represents one simulated week of additional outreach. The records do not measure staff hours, delivered services, or deaths prevented.

The missed-start table records alert eligibility, threshold status, and capacity separately. The reason column checks for missing inputs, no alert, a score below or tied at the cutoff, and exhausted capacity, in that order.
