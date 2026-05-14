# Statistical and decision rules (predeclared)

## Primary analysis window
- Time unit: CDC MMWR week (Sunday–Saturday).
- Primary season: MMWR weeks **18–39** (heat season).
- Population: adults **≥65 years** (weekly aggregated outcome).

## Forecast evaluation
- Split scheme: rolling-origin (walk-forward) evaluation.
- Lead times: 1–3 weeks.
- Baseline model: harmonic seasonal regression (sin/cos terms).
- Augmented model: ridge regression with the same seasonal terms plus climate signals:
  - population-weighted heat-index proxy
  - hot-day accumulation (≥90°F)
  - non-cooling nights (TMIN ≥75°F)
  - advisory proxy (TMAX ≥95°F days)
- Primary metric: MAE on weekly outcome rate; paired comparisons use matched prediction weeks.
- Uncertainty: moving-block bootstrap on paired error differences with an automatically selected block length.

## Decision-analytic evaluation
- Event definition: week is an “event” if the outcome is ≥ empirical quantile `q` computed on the training window.
- Default quantile: `q = 0.90`; sensitivity is reported for `q ∈ {0.85, 0.90, 0.95}`.
- Cost ratios (miss:false-alarm): `{5, 10, 50, 100}`.
- Policies:
  - `hazard_only`: threshold on hazard proxy score
  - `health_risk`: threshold on predicted excess risk (ridge − baseline)
- Thresholds are calibrated online using training data only (no look-ahead).

