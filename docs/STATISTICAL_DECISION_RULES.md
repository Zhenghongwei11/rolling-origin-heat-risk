# Statistical and decision rules

## Primary analysis window
- Time unit: CDC MMWR week.
- Primary season: MMWR weeks 18–39.
- Population: US adults aged 65 years and older.
- Outcome: weekly ICD-10 X30 heat-related mortality rate per 100,000.

## Forecast evaluation
- Split scheme: leakage-safe rolling-origin evaluation with an expanding training window.
- Lead times: 1–3 weeks.
- Baseline model: harmonic seasonal regression using sine/cosine annual terms.
- Primary model: ridge regression with the same seasonal terms plus population-weighted climate signals; ridge regularization is selected within each rolling training window.
- Comparator sensitivity analyses: same-season historical median, persistence, autoregressive seasonal ridge, one- and two-week delayed autoregressive variants, Poisson offset count model, and quadratic distributed-lag ridge sensitivity.
- Primary metric: paired MAE difference on matched prediction weeks.
- Uncertainty: moving-block bootstrap with fixed reproducible seeds, plus block-length sensitivity.

## Decision analysis
- Event definition: high-mortality week defined by the empirical outcome quantile in the training window.
- Primary quantile: q = 0.90; sensitivity: q = 0.85 and q = 0.95.
- Cost ratios (miss:false alarm): 5, 10, 50, and 100.
- Policies: hazard-only thresholding and health-risk thresholding.
- Thresholds are calibrated online using training-window data only.
