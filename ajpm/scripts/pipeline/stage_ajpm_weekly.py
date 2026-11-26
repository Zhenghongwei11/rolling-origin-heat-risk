#!/usr/bin/env python3
"""Backtest heat-mortality alerts against a native CDC WONDER weekly export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

if __package__:
    from .ajpm_weekly_input import EXPORT_NAME, WONDER_URL, read_wonder_weekly, sha256
    from .stage_analysis import seasonal_terms
    from .stage_preprocess import build_weekly_climate_by_station, build_weekly_climate_weighted
else:
    from ajpm_weekly_input import EXPORT_NAME, WONDER_URL, read_wonder_weekly, sha256
    from stage_analysis import seasonal_terms
    from stage_preprocess import build_weekly_climate_by_station, build_weekly_climate_weighted

ROOT = Path(__file__).resolve().parents[2]
OBSERVED = "observed_heat_score"
ARCHIVED = "forecast_heat_score"
OUT_DIR = ROOT / "results/ajpm"
MIN_TRAIN_WEEKS = 30
MIN_TRAIN_SEASONS = 2
LABEL_DELAY_MONTHS = 6
ALERT_BUDGET = 0.15
EVENT_QUANTILE = 0.90
SUPPRESSED_COUNTS = np.arange(1, 10)


def read_observed_weather(path: Path) -> pd.DataFrame:
    weather = pd.read_csv(path)
    require = {"DATE", "STATION", "TMAX", "TMIN", "weight", "station_label"}
    if require - set(weather):
        raise ValueError("The NOAA input must contain dates, station IDs, temperatures, labels and weights.")
    weather["DATE"] = pd.to_datetime(weather["DATE"], format="%Y-%m-%d", errors="raise")
    if weather.duplicated(["STATION", "DATE"]).any():
        raise ValueError("Duplicate NOAA station/date.")
    stations = build_weekly_climate_by_station(weather)
    # A weekly composite must have equal temporal and geographic coverage throughout.
    stations = stations[stations["n_daily_records"].eq(7)]
    if stations.empty:
        raise ValueError("The NOAA input contains no complete station weeks.")
    composite = build_weekly_climate_weighted(stations)
    complete = composite[composite["n_stations"].eq(weather["STATION"].nunique())]
    return complete[["week_start", "heat_index_pwmean"]].rename(
        columns={"week_start": "observed_week", "heat_index_pwmean": OBSERVED}
    )


def join_archived_weather(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    archive = pd.read_csv(path)
    required = {"target_week", "issued_at_utc", ARCHIVED}
    if required - set(archive):
        raise ValueError(f"Archived weather input requires {', '.join(sorted(required))}.")
    issue = archive["issued_at_utc"].astype(str)
    if not issue.str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|\+00:00)").all():
        raise ValueError("Use ISO 8601 UTC timestamps for issued_at_utc.")
    archive["issued_at_utc"] = pd.to_datetime(issue, format="ISO8601", utc=True)
    archive["target_week"] = pd.to_datetime(archive["target_week"], format="%Y-%m-%d")
    archive[ARCHIVED] = pd.to_numeric(archive[ARCHIVED])
    if (not archive["target_week"].dt.dayofweek.eq(6).all() or
            not np.isfinite(archive[ARCHIVED]).all() or
            archive.duplicated(["target_week", "issued_at_utc"]).any()):
        raise ValueError("Archived forecast rows must have unique target/issue pairs, finite scores and Sunday targets.")
    pairs = frame[["target_week", "issue_at_utc"]].merge(archive[list(required)], on="target_week")
    age = pairs["issue_at_utc"] - pairs["issued_at_utc"]
    timely = pairs[age.between(pd.Timedelta(0), pd.Timedelta(days=7))]
    latest = timely.sort_values("issued_at_utc").drop_duplicates("target_week", keep="last")
    return frame.merge(latest[["target_week", "issued_at_utc", ARCHIVED]], on="target_week", how="left")


def alert_threshold(scores: np.ndarray) -> float:
    """Cap the training alert rate without splitting ties."""
    n_alerts = int(np.floor(ALERT_BUDGET * len(scores)))
    return float(np.nextafter(np.sort(scores)[-(n_alerts + 1)], np.inf))


def fit_count_risk(train: np.ndarray, test: np.ndarray, deaths: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit Poisson means using the total probability of 1–9 for suppressed counts."""
    observed = np.isfinite(deaths)
    x = np.column_stack([np.ones(len(train)), train])
    z = np.r_[1, test]
    log_factorial = gammaln(SUPPRESSED_COUNTS + 1)
    penalty = np.r_[np.zeros(3), np.ones(x.shape[1] - 3)]

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = x @ beta
        mu = np.exp(eta)
        ll = -mu.copy()
        ll[observed] += deaths[observed] * eta[observed] - gammaln(deaths[observed] + 1)
        expected = deaths.copy()
        scores = eta[~observed, None] * SUPPRESSED_COUNTS - log_factorial
        normalization = logsumexp(scores, axis=1)
        ll[~observed] += normalization
        expected[~observed] = np.exp(scores - normalization[:, None]) @ SUPPRESSED_COUNTS
        return float(-ll.sum() + 0.5 * (penalty * beta**2).sum()), x.T @ (mu - expected) + penalty * beta

    initial = np.zeros(x.shape[1])
    initial[0] = np.log(max(1.0, float(np.nanmean(deaths))))
    fitted = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=[(-12, 12)] * len(initial))
    if not fitted.success:
        raise ValueError(f"The suppressed-count Poisson model failed to converge: {fitted.message}")
    return np.exp(x @ fitted.x), float(np.exp(z @ fitted.x))


def backtest(frame: pd.DataFrame, scope: str, predictors: list[str], first_test_year: int) -> list[dict]:
    support = frame[frame["status"].isin(["observed", "suppressed"])].dropna(subset=predictors)
    output = []
    for test in support[support["mmwr_year"].ge(first_test_year)].itertuples(index=False):
        train = support[
            support["mmwr_year"].lt(test.mmwr_year) &
            support["label_eligible_at_utc"].le(test.issue_at_utc)
        ]
        if len(train) < MIN_TRAIN_WEEKS or train["mmwr_year"].nunique() < MIN_TRAIN_SEASONS:
            continue
        y_train = train["deaths"].to_numpy(dtype=float, na_value=np.nan)
        # The upper bounds determine the rank of the event cutpoint if it exceeds 9.
        upper = np.where(np.isfinite(y_train), y_train, SUPPRESSED_COUNTS[-1])
        high = float(np.quantile(upper, EVENT_QUANTILE, method="higher"))
        if high <= SUPPRESSED_COUNTS[-1]:
            continue
        train_week = train["mmwr_week"].to_numpy()
        season_train = seasonal_terms(train_week)
        season_test = seasonal_terms(np.array([test.mmwr_week]))[0]
        train_base, test_base = fit_count_risk(season_train, season_test, y_train)
        methods = [("seasonal", train_base, test_base, test_base)]
        sources = {OBSERVED: "observed", ARCHIVED: "archived"}
        for predictor in predictors:
            train_weather = train[predictor].to_numpy()
            test_weather = float(getattr(test, predictor))
            center = train_weather.mean()
            scale = train_weather.std() or 1.0
            x_train = np.column_stack([season_train, (train_weather - center) / scale])
            x_test = np.r_[season_test, (test_weather - center) / scale]
            train_risk, test_risk = fit_count_risk(x_train, x_test, y_train)
            source = sources[predictor]
            methods.append((f"{source}_weather_risk", train_risk, test_risk, test_risk))
            methods.append((f"{source}_hazard_only", train_weather, test_weather, np.nan))
        for model, train_score, score, predicted in methods:
            cutoff = alert_threshold(train_score)
            output.append({
                "scope": scope, "horizon_weeks": test.horizon_weeks,
                "mmwr_year": test.mmwr_year, "target_week": test.target_week,
                "issue_at_utc": test.issue_at_utc,
                "archived_issue_at_utc": getattr(test, "issued_at_utc", pd.NaT),
                "training_weeks": len(train),
                "latest_training_target": train["target_week"].max(),
                "latest_training_eligibility": train["label_eligible_at_utc"].max(),
                "model": model, "outcome_status": test.status, "observed_deaths": test.deaths,
                "predicted_deaths": predicted, "event_threshold_deaths": high,
                "event": int(test.status == "observed" and test.deaths >= high),
                "score": score, "alert_threshold": cutoff,
                "training_alert_fraction": float(np.mean(train_score >= cutoff)),
                "alert": int(score >= cutoff),
            })
    return output


def summarize(ledger: pd.DataFrame, by_season: bool = False) -> pd.DataFrame:
    rows = []
    keys = ["scope", "horizon_weeks"]
    if by_season:
        keys.append("mmwr_year")
    for group, scope_rows in ledger.groupby(keys, sort=False):
        baseline = scope_rows[scope_rows.model.eq("seasonal")].set_index("target_week")
        baseline_error = (baseline.observed_deaths - baseline.predicted_deaths).abs()
        base_alert = baseline.alert.eq(1)
        for model, sub in scope_rows.groupby("model", sort=False):
            sub = sub.set_index("target_week")
            y, alert = sub.event.eq(1), sub.alert.eq(1)
            tp, fp, fn, tn = (int(mask.sum()) for mask in (y & alert, ~y & alert, y & ~alert, ~y & ~alert))
            error = (sub.observed_deaths - sub.predicted_deaths).abs()
            delta = (baseline_error - error).dropna()
            lo = hi = np.nan
            if delta.groupby(sub.mmwr_year).ngroups >= 3:
                clusters = delta.groupby(sub.mmwr_year).agg(["sum", "count"])
                draws = np.random.default_rng(42).integers(len(clusters), size=(2000, len(clusters)))
                boot = clusters["sum"].to_numpy()[draws].sum(axis=1) / clusters["count"].to_numpy()[draws].sum(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append({
                **dict(zip(keys, group)), "model": model, "weeks": len(sub),
                "seasons": sub.mmwr_year.nunique(), "exact_mae_weeks": int(error.count()),
                "mae_deaths": error.mean(),
                "mae_gain_vs_seasonal": delta.mean(), "mae_gain_ci_lower": lo, "mae_gain_ci_upper": hi,
                "alerted_events": tp, "missed_events": fn, "false_alerts": fp, "true_negatives": tn,
                "additional_events_vs_seasonal": tp - int((y & base_alert).sum()),
                "additional_false_alerts_vs_seasonal": fp - int((~y & base_alert).sum()),
                "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "false_alerts_per_100_weeks": 100 * fp / len(sub),
                "alert_fraction": (tp + fp) / len(sub),
            })
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> None:
    if not 2018 <= args.start_year < args.first_test_year <= args.end_year <= 2099:
        raise ValueError("Require 2018 <= start year < first test year <= end year <= 2099.")
    outcome = read_wonder_weekly(args.wonder, args.start_year, args.end_year)
    weather = read_observed_weather(args.noaa)
    outcome["label_eligible_at_utc"] = (
        outcome["target_week"] + pd.Timedelta(days=7) + pd.DateOffset(months=LABEL_DELAY_MONTHS)
    ).dt.tz_localize("UTC")
    coverage = outcome.groupby(["mmwr_year", "status"]).size().unstack(fill_value=0)
    coverage = coverage.reindex(columns=["observed", "suppressed", "missing"], fill_value=0)
    coverage["observed_fraction"] = coverage["observed"] / coverage.sum(axis=1)
    output = []
    for horizon in (1, 2, 3):
        frame = outcome.assign(
            horizon_weeks=horizon,
            observed_week=outcome["target_week"] - pd.Timedelta(weeks=horizon),
            issue_at_utc=(outcome["target_week"] - pd.Timedelta(weeks=horizon - 1)
                          + pd.Timedelta(hours=12)).dt.tz_localize("UTC"),
        ).merge(weather, on="observed_week", how="left", validate="many_to_one")
        output.extend(backtest(frame, "observed_weather", [OBSERVED], args.first_test_year))
        if args.forecast:
            archived = join_archived_weather(frame, args.forecast)
            output.extend(backtest(archived, "matched_archived_weather", [OBSERVED, ARCHIVED], args.first_test_year))
    ledger = pd.DataFrame(output)
    if ledger.empty or not ledger["horizon_weeks"].eq(1).any():
        raise ValueError("No one-week evaluation is possible. Check the native-count and weather coverage.")
    if args.forecast and not (ledger["scope"].eq("matched_archived_weather") & ledger["horizon_weeks"].eq(1)).any():
        raise ValueError("Archived weather input cannot support a matched one-week backtest.")
    ledger["observed_deaths"] = ledger["observed_deaths"].astype("Int64")
    tables = {
        "weekly_outcomes.tsv": outcome, "weekly_coverage.tsv": coverage.reset_index(),
        "backtest_ledger.tsv": ledger, "benchmark_summary.tsv": summarize(ledger),
        "benchmark_by_season.tsv": summarize(ledger, by_season=True),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        work = Path(temporary)
        for name, table in tables.items():
            table.to_csv(work / name, sep="\t", index=False)
        sources = {"cdc_wonder": args.wonder, "noaa": args.noaa, "archived_weather": args.forecast}
        manifest = {
            "outcome": "US 65+ X30 underlying-cause native MMWR week deaths",
            "cdc_wonder_url": WONDER_URL,
            "input_sha256": {name: sha256(path) for name, path in sources.items() if path},
            "study_years": [args.start_year, args.end_year], "first_test_year": args.first_test_year,
            "label_delay_months_floor": LABEL_DELAY_MONTHS, "event_quantile": EVENT_QUANTILE,
            "training_alert_budget": ALERT_BUDGET, "primary_horizon_weeks": 1,
            "suppressed_count_interval": [int(SUPPRESSED_COUNTS[0]), int(SUPPRESSED_COUNTS[-1])],
            "output_sha256": {name: sha256(work / name) for name in tables},
        }
        (work / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in [*tables, "run_manifest.json"]:
            (work / name).replace(args.output / name)
    print(f"AJPM weekly benchmark written to {args.output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wonder", type=Path, default=ROOT / "data/raw/ajpm" / EXPORT_NAME)
    parser.add_argument("--noaa", type=Path, default=ROOT / "data/raw/noaa_daily_station.csv")
    parser.add_argument("--forecast", type=Path, help="Optional CSV of archived issued forecasts")
    parser.add_argument("--output", type=Path, default=OUT_DIR)
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--first-test-year", type=int, default=2021)
    try:
        run(parser.parse_args())
    except (OSError, ValueError) as exc:
        print(f"AJPM benchmark stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
