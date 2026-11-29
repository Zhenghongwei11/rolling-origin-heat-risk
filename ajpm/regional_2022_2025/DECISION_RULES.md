# Regional analysis decision rules

- Evaluate CDC MMWR weeks 18–39 in the contiguous South and West. The cutoff is Saturday at 21:00 UTC before the target week. The 2025 season is a retrospective temporal holdout.
- Fit each region separately. The target is a high-mortality week under the identifiable 90th percentile of weekly deaths from eligible earlier seasons. A high week after a known non-high week is an episode start. The first week of a season has no previous in-season label.
- Apply a nine-month reporting lag for mortality history. Estimate forecast bias on previous forecast seasons. Divide predictions by the historical mortality threshold before calibrating the standalone model alarm rules.
- A candidate week has positive reach from an advisory or warning in effect at the cutoff and has forecast inputs. The NWS rule ranks severity and older-adult reach. The augmented rule adds a within-region mortality-score rank to the reach component. Use a common cap of three weeks per region and season for the primary replay, and repeat with caps of one to six weeks.
- Calibrate the two policy cutoffs from eligible prior seasons beginning in 2021. Compare paired onset captures with a two-sided exact McNemar test. Report binomial Wilson intervals for capture and positive predictive value.
