#!/usr/bin/env python3
"""Evaluate paired mortality alert rules with archived target-week temperatures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audit_ajpm_mcod import EVAL_YEARS, MCOD_SOURCE, YEARS
from .stage_ajpm_regional import (
    DATA, HEAT_SEASON, POPULATION, RESULTS, SOURCE, aggregate_exposure, classify, cutoff_bounds,
    mmwr_start, read_outcomes, read_population, read_weather, sha256,
)
from .stage_ajpm_weekly import fit_count_risk, seasonal_terms
from .validate_ajpm_2025 import CAP, compare, training_cutoffs

ROOT = Path(__file__).resolve().parents[2]
OUT = RESULTS / "as_issued"
DESIGN = ROOT / "openspec/changes/evaluate-as-issued-regional-heat-warning/design.md"
REGIONS = ("South", "West")
LEADS = list(range(36, 181, 24))
METHODS = {
    "season_trend": (None, None),
    "season_trend_prior_tmax": ("prior_tmax", "prior_tmax"),
    "season_trend_forecast_tmax": ("target_observed_tmax", "forecast_tmax"),
}


def read_forecast(folder: Path, weights: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    files = {}
    rows = []
    provenance = []
    signature = set()
    for year in EVAL_YEARS:
        for week in HEAT_SEASON:
            target = mmwr_start(year, week)
            path = folder / f"{target.date().isoformat()}.json"
            if not path.is_file():
                continue
            source = json.loads(path.read_text())
            target_utc = target.tz_localize("UTC")
            cycle = pd.Timestamp(source["cycle_utc"])
            if (source["target_week"] != target.date().isoformat() or source["temperature_unit"] != "C"
                    or cycle != target_utc - pd.Timedelta(hours=12)
                    or [i["lead_hours"] for i in source["inputs"]] != LEADS
                    or not all(cycle <= pd.Timestamp(i["archive_timestamp"]) <= target_utc - pd.Timedelta(hours=3)
                               and i["minimum_state_area_coverage"] >= .95 for i in source["inputs"])
                    or set(source["state_means"]) != set(weights.fips)):
                raise ValueError(f"Invalid or incomplete forecast provenance: {path}")
            for item in source["inputs"]:
                lead = item["lead_hours"]
                expected_key = f"blend.{cycle:%Y%m%d}/12/core/blend.t12z.core.f{lead:03d}.co.grib2"
                if (item["key"] != expected_key or not 0 <= item["byte_start"] <= item["byte_end"]
                        or len(item["sha256"]) != 64):
                    raise ValueError(f"Invalid forecast object identity: {path}")
                valid_to = cycle + pd.Timedelta(hours=lead)
                provenance.append({"target_week": target.date().isoformat(), "cycle_utc": cycle,
                                   "valid_from_utc": valid_to - pd.Timedelta(hours=12),
                                   "valid_to_utc": valid_to, **item})
            signature.add((source["boundary_sha256"], source["forecast_grid_sha256"]))
            files[path.name] = sha256(path)
            rows.extend((target, fips, temperature) for fips, temperature in source["state_means"].items())
    if len(signature) != 1:
        raise ValueError("Expected available forecasts on one validated geometry and grid.")
    weather = pd.DataFrame(rows, columns=["target_week", "fips", "tmax"])
    if not weather.tmax.between(-70, 70).all():
        raise ValueError("Forecast Tmax is outside the expected range in degrees Celsius.")
    return aggregate_exposure(weather.merge(weights, on="fips", validate="many_to_one")), files, pd.DataFrame(provenance)


def observed_weather(weights: pd.DataFrame):
    prior, files = read_weather(DATA / "noaa", weights, years=YEARS)
    target, target_files = read_weather(DATA / "noaa", weights, years=YEARS, day_offsets=range(7))
    cols = ["region", "target_week", "regional_tmax"]
    prior = aggregate_exposure(prior)[cols].rename(columns={"regional_tmax": "prior_tmax"})
    target = aggregate_exposure(target)[cols].rename(columns={"regional_tmax": "target_observed_tmax"})
    return prior.merge(target, on=["region", "target_week"], validate="one_to_one"), files | target_files


def score(models_on: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    mean_year = history.mmwr_year.mean()
    train_season = np.column_stack([seasonal_terms(history.mmwr_week), history.mmwr_year - mean_year])
    forecast_season = np.column_stack([seasonal_terms(models_on.mmwr_week), models_on.mmwr_year - mean_year])
    y = history.deaths.to_numpy(dtype=float, na_value=np.nan)
    scores = []
    for model, (train_column, forecast_column) in METHODS.items():
        train, future = train_season, forecast_season
        if train_column is not None:
            climatology = history.groupby("mmwr_week")[train_column].mean()
            historical_anomaly = history[train_column] - history.mmwr_week.map(climatology)
            forecast_anomaly = models_on[forecast_column] - models_on.mmwr_week.map(climatology)
            scale = historical_anomaly.std(ddof=0) or 1.0
            train = np.column_stack([train, historical_anomaly / scale])
            future = np.column_stack([future, forecast_anomaly / scale])
        predicted = np.array([fit_count_risk(train, row, y)[1] for row in future])
        if not np.isfinite(predicted).all():
            raise ValueError(f"Nonfinite forecast scores for {model}.")
        scores.append(models_on.assign(model=model, score=predicted))
    return pd.concat(scores, ignore_index=True)


def evaluate(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparisons = []
    coverage = []
    for region, data in frame[frame.region.isin(REGIONS)].groupby("region", sort=False):
        available = data.target_week + pd.Timedelta(days=7) + pd.DateOffset(months=9)
        after_season = available.groupby(data.mmwr_year).transform("max")
        model_weeks = data.dropna(subset=["prior_tmax", "forecast_tmax"])
        complete_weather = model_weeks.groupby("mmwr_year").target_week.transform("size").eq(len(HEAT_SEASON))
        for year in EVAL_YEARS:
            issue = mmwr_start(year, HEAT_SEASON.start) - pd.Timedelta(hours=3)
            history = data[after_season.le(issue)]
            if (history.status.eq("missing").any()
                    or history[["prior_tmax", "target_observed_tmax"]].isna().any().any()):
                raise ValueError(f"Incomplete outcome or observation history for {region} {year}")
            lo, hi = cutoff_bounds(history)
            test = data[data.mmwr_year.eq(year)]
            calib = model_weeks[model_weeks.mmwr_year.lt(year) & complete_weather]
            usable = len(calib) > 0 and lo == hi and lo > 9
            support = test.prior_tmax.notna() & test.forecast_tmax.notna()
            coverage.append({
                "region": region, "year": year, "target_weeks": len(test),
                "forecast_weeks": int(test.forecast_tmax.notna().sum()),
                "paired_weeks": int(support.sum()) if usable else 0,
                "calibration_weeks": len(calib), "training_years": history.mmwr_year.nunique(),
                "threshold_low": lo, "threshold_high": hi,
            })
            if not usable or not support.any():
                continue
            if test.status.eq("missing").any():
                raise ValueError(f"Incomplete target outcome coverage for {region} {year}")
            labeled = classify(test, lo).loc[support]
            scored = score(pd.concat([calib, labeled], ignore_index=True), history)
            cutoffs = training_cutoffs(scored[scored.mmwr_year.lt(year)])
            for model, selected in scored[scored.mmwr_year.eq(year)].groupby("model", sort=False):
                selected = selected.sort_values("target_week").copy()
                selected["cutoff"] = cutoffs[model]
                allowed = selected.score.ge(cutoffs[model])
                selected["alert"] = allowed & allowed.cumsum().le(CAP)
                selected["issue_at_utc"] = selected.target_week.dt.tz_localize("UTC") - pd.Timedelta(hours=3)
                selected["hours_before_target_week"] = 3
                selected["last_training_year"] = int(history.mmwr_year.max())
                selected["n_calibration_weeks"] = len(calib)
                selected["event_threshold"] = lo
                comparisons.append(selected)
    if not comparisons:
        raise ValueError("No region-season has both complete prior forecast calibration and paired target weeks.")
    ledger = pd.concat(comparisons, ignore_index=True)
    if (not ledger.groupby(["region", "target_week"]).model.nunique().eq(len(METHODS)).all()
            or ledger.groupby(["region", "mmwr_year", "model"]).alert.sum().max() > CAP):
        raise ValueError("Comparison model support or alert capacity differs from the fixed rule.")
    return ledger, pd.DataFrame(coverage)


def paired_counts(ledger: pd.DataFrame) -> pd.DataFrame:
    weeks = ledger.pivot(index=["region", "target_week", "high", "onset"], columns="model", values="alert")
    weeks = weeks.reset_index()
    forecast = weeks.season_trend_forecast_tmax
    rows = []
    for comparator in ("season_trend", "season_trend_prior_tmax"):
        base = weeks[comparator]
        for label, mask in [("onset", weeks.onset), ("other_high", weeks.high & ~weeks.onset),
                            ("low", ~weeks.high)]:
            rows.append({"comparator": comparator, "week_type": label, "weeks": int(mask.sum()),
                         "both": int((mask & forecast & base).sum()),
                         "forecast_only": int((mask & forecast & ~base).sum()),
                         "comparator_only": int((mask & base & ~forecast).sum()),
                         "neither": int((mask & ~base & ~forecast).sum())})
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=OUT / "nbm_weeks")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--diagnostic-partial", action="store_true",
                        help="Permit missing forecast weeks in a separate output directory.")
    args = parser.parse_args()
    if args.diagnostic_partial and args.output.resolve() == OUT.resolve():
        parser.error("Partial diagnostics require a separate --output directory.")
    weights = read_population(POPULATION)
    outcome = read_outcomes(MCOD_SOURCE, years=YEARS, multiple_cause=True)
    forecast, weeks, provenance = read_forecast(args.forecast, weights)
    expected = len(EVAL_YEARS) * len(HEAT_SEASON)
    if len(weeks) != expected and not args.diagnostic_partial:
        raise ValueError(f"Forecast acquisition incomplete: {len(weeks)}/{expected} weeks validated.")
    observed, observed_sources = observed_weather(weights)
    forecast = forecast[["region", "target_week", "regional_tmax"]].rename(columns={"regional_tmax": "forecast_tmax"})
    keys = ["region", "target_week"]
    exposures = observed.merge(
        forecast, on=keys, how="left", validate="one_to_one"
    )
    dataset = outcome.merge(exposures, on=keys, validate="one_to_one")
    ledger, coverage = evaluate(dataset)
    summary = compare(ledger)
    summary["onsets_missed"] = summary.episodes_with_known_onset - summary.onsets_captured
    regional = pd.concat([
        compare(rows).assign(region=region, year=year)
        for (region, year), rows in ledger.groupby(["region", "mmwr_year"])
    ], ignore_index=True)
    regional["onsets_missed"] = regional.episodes_with_known_onset - regional.onsets_captured
    common_weather = exposures[exposures.region.isin(REGIONS)].dropna(subset=["forecast_tmax"]).copy()
    common_weather["forecast_minus_observed_c"] = common_weather.forecast_tmax - common_weather.target_observed_tmax
    common_weather["absolute_difference_c"] = common_weather.forecast_minus_observed_c.abs()
    differences = common_weather.groupby("region", as_index=False).agg(
        weeks=("target_week", "size"), mean_difference_c=("forecast_minus_observed_c", "mean"),
        mean_absolute_difference_c=("absolute_difference_c", "mean"),
    )
    tables = [("model_ledger", ledger), ("model_coverage", coverage), ("model_summary", summary),
              ("models_by_region_and_season", regional), ("paired_alerts", paired_counts(ledger)),
              ("forecast_provenance", provenance), ("temperature_proxy_difference", differences)]
    if coverage.forecast_weeks.eq(len(HEAT_SEASON)).all():
        underlying = read_outcomes(SOURCE, years=YEARS).merge(exposures, on=keys, validate="one_to_one")
        underlying_ledger, underlying_coverage = evaluate(underlying)
        common_seasons = underlying_coverage.loc[underlying_coverage.paired_weeks.gt(0), ["region", "year"]]
        primary_matched = ledger.merge(common_seasons, left_on=["region", "mmwr_year"],
                                       right_on=["region", "year"], validate="many_to_one")
        sensitivity = pd.concat([
            compare(primary_matched).assign(definition="any_mention_x30_or_t67"),
            compare(underlying_ledger).assign(definition="underlying_x30"),
        ], ignore_index=True)
        sensitivity["onsets_missed"] = sensitivity.episodes_with_known_onset - sensitivity.onsets_captured
        tables.extend([("endpoint_sensitivity", sensitivity), ("underlying_x30_coverage", underlying_coverage)])
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables:
        table.to_csv(args.output / f"{name}.tsv", sep="\t", index=False)
    (args.output / "model_inputs.json").write_text(json.dumps({
        "design_sha256": sha256(DESIGN), "mortality_sha256": sha256(MCOD_SOURCE),
        "underlying_x30_sha256": sha256(SOURCE), "evaluator_sha256": sha256(Path(__file__)),
        "expected_forecast_weeks": expected, "diagnostic_partial": args.diagnostic_partial,
        "population_sha256": sha256(POPULATION), "observed": observed_sources, "forecast": weeks,
    }, indent=2) + "\n")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
