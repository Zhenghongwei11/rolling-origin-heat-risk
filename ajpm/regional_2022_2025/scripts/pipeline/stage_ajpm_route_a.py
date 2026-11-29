#!/usr/bin/env python3
"""Evaluate paired mortality alert rules with archived target-week temperatures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .audit_ajpm_mcod import EVAL_YEARS, MCOD_SOURCE, YEARS
from .stage_ajpm_regional import (
    DATA, HEAT_SEASON, POPULATION, RESULTS, SOURCE, aggregate_exposure, classify, cutoff_bounds,
    mmwr_start, read_outcomes, read_population, read_weather, sha256,
)
from .stage_ajpm_weekly import fit_count_risk, seasonal_terms
from .validate_ajpm_2025 import CAP, compare, training_cutoffs

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = RESULTS / "as_issued"
OUT = RESULTS / "route_a/as_issued"
DESIGN = ROOT / "openspec/changes/evaluate-as-issued-regional-heat-warning/design.md"
W92_SOURCE = DATA / "wonder_mcod_x30_or_t67_and_w92_conus_regions_2018_2024.tsv"
REGIONS = ("South", "West")
LEADS = list(range(36, 181, 24))
METHODS = {
    "season_trend": (None, None),
    "season_trend_prior_tmax": ("prior_tmax", "prior_tmax"),
    "season_trend_forecast_tmax": ("target_observed_tmax", "forecast_tmax"),
}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return proportion and 95% Wilson score confidence interval."""
    if total <= 0:
        return (np.nan, np.nan, np.nan)
    p = successes / total
    denom = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * total)) / total)) / denom
    return (float(p), float(max(0.0, center - half)), float(min(1.0, center + half)))


def discrimination_stats(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Compute exact tie-aware AUROC and average-precision AUPRC."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return (np.nan, np.nan)
    ranks = rankdata(s, method="average")
    auroc = float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    order = np.argsort(-s, kind="mergesort")
    sorted_y = y[order].astype(float)
    tp = np.cumsum(sorted_y)
    sorted_scores = s[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    true_positives = tp[ends]
    precision = true_positives / (ends + 1)
    auprc = float((precision * np.diff(true_positives, prepend=0)).sum() / n_pos)
    return (auroc, auprc)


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


def evaluate(
    frame: pd.DataFrame, *, bias_correct: bool = True, normalize_by_threshold: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate models with strictly out-of-sample calibration, OOS bias correction, and threshold normalization."""
    comparisons = []
    coverage = []
    all_oos_scores = []
    for region, data in frame[frame.region.isin(REGIONS)].groupby("region", sort=False):
        available = data.target_week + pd.Timedelta(days=7) + pd.DateOffset(months=9)
        after_season = available.groupby(data.mmwr_year).transform("max")

        # First compute strictly out-of-sample scores for every EVAL_YEAR (2021..2024)
        oos_by_year = {}
        thresholds_by_year = {}
        history_by_year = {}
        for cy in sorted(EVAL_YEARS):
            issue = mmwr_start(cy, HEAT_SEASON.start) - pd.Timedelta(hours=3)
            history = data[after_season.le(issue)]
            if (history.status.eq("missing").any()
                    or history[["prior_tmax", "target_observed_tmax"]].isna().any().any()):
                raise ValueError(f"Incomplete outcome or observation history for {region} {cy}")
            lo, hi = cutoff_bounds(history)
            thresholds_by_year[cy] = (lo, hi, len(history))
            history_by_year[cy] = history

            test = data[data.mmwr_year.eq(cy)].copy()
            support = test.prior_tmax.notna() & test.forecast_tmax.notna()
            if not (lo == hi and lo > 9) or not support.any():
                continue
            if test.status.eq("missing").any():
                raise ValueError(f"Incomplete target outcome coverage for {region} {cy}")

            labeled = classify(test, lo).loc[support].copy()
            labeled["raw_forecast_tmax"] = labeled["forecast_tmax"]
            if bias_correct:
                prior_fc = data[data.mmwr_year.lt(cy) & data.forecast_tmax.notna() & data.target_observed_tmax.notna()]
                bias_c = float((prior_fc["forecast_tmax"] - prior_fc["target_observed_tmax"]).mean()) if not prior_fc.empty else 0.0
            else:
                bias_c = 0.0
            labeled["forecast_tmax"] = labeled["raw_forecast_tmax"] - bias_c
            labeled["applied_nbm_bias_c"] = bias_c

            scored = score(labeled, history)
            scored["raw_predicted_deaths"] = scored["score"]
            scored["event_threshold"] = lo
            if normalize_by_threshold:
                scored["score"] = scored["raw_predicted_deaths"] / float(lo)
            oos_by_year[cy] = scored
            all_oos_scores.append(scored)

        # Evaluate each year using ONLY strictly earlier out-of-sample calibration years
        for year in sorted(EVAL_YEARS):
            lo, hi, _ = thresholds_by_year[year]
            history = history_by_year[year]
            test = data[data.mmwr_year.eq(year)]
            support = test.prior_tmax.notna() & test.forecast_tmax.notna()
            prior_oos = [oos_by_year[py] for py in sorted(oos_by_year) if py < year]
            calib = pd.concat(prior_oos, ignore_index=True) if prior_oos else pd.DataFrame()
            calib_weeks = len(calib) // len(METHODS) if not calib.empty else 0
            usable = (not calib.empty) and (year in oos_by_year) and lo == hi and lo > 9

            coverage.append({
                "region": region, "year": year, "target_weeks": len(test),
                "forecast_weeks": int(test.forecast_tmax.notna().sum()),
                "paired_weeks": int(support.sum()) if usable else 0,
                "calibration_weeks": calib_weeks, "training_years": history.mmwr_year.nunique(),
                "threshold_low": lo, "threshold_high": hi,
            })
            if not usable or not support.any():
                continue

            cutoffs = training_cutoffs(calib)
            eval_scored = oos_by_year[year]
            for model, selected in eval_scored.groupby("model", sort=False):
                selected = selected.sort_values("target_week").copy()
                selected["cutoff"] = cutoffs[model]
                allowed = selected.score.ge(cutoffs[model])
                selected["alert"] = allowed & allowed.cumsum().le(CAP)
                selected["issue_at_utc"] = selected.target_week.dt.tz_localize("UTC") - pd.Timedelta(hours=3)
                selected["hours_before_target_week"] = 3
                selected["last_training_year"] = int(history.mmwr_year.max())
                selected["n_calibration_weeks"] = calib_weeks
                comparisons.append(selected)

    if not comparisons:
        raise ValueError("No region-season has both complete prior forecast calibration and paired target weeks.")
    ledger = pd.concat(comparisons, ignore_index=True)
    if (not ledger.groupby(["region", "target_week"]).model.nunique().eq(len(METHODS)).all()
            or ledger.groupby(["region", "mmwr_year", "model"]).alert.sum().max() > CAP):
        raise ValueError("Comparison model support or alert capacity differs from the fixed rule.")
    oos_table = pd.concat(all_oos_scores, ignore_index=True) if all_oos_scores else pd.DataFrame()
    return ledger, pd.DataFrame(coverage), oos_table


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


def compute_forecast_skill(exposures: pd.DataFrame) -> pd.DataFrame:
    """Compute NBM vs nClimGrid-Daily forecast error and correlation metrics."""
    common = exposures[exposures.region.isin(REGIONS)].dropna(subset=["forecast_tmax", "target_observed_tmax"]).copy()
    common["year"] = common.target_week.dt.year
    rows = []
    subsets = [
        ("South", "2021-2024", common[common.region.eq("South")]),
        ("West", "2021-2024", common[common.region.eq("West")]),
        ("South and West", "2021-2024", common),
        ("South", "2022-2024", common[common.region.eq("South") & common.year.ge(2022)]),
        ("West", "2022-2024", common[common.region.eq("West") & common.year.ge(2022)]),
        ("South and West", "2022-2024", common[common.year.ge(2022)]),
    ]
    for region, period, sub in subsets:
        diff = sub["forecast_tmax"] - sub["target_observed_tmax"]
        rho, _ = spearmanr(sub["forecast_tmax"], sub["target_observed_tmax"])
        rows.append({
            "region": region, "period": period, "weeks": len(sub),
            "mean_difference_c": float(diff.mean()),
            "median_difference_c": float(diff.median()),
            "mean_absolute_difference_c": float(diff.abs().mean()),
            "rmse_c": float(np.sqrt(np.mean(diff ** 2))),
            "pearson_r": float(sub["forecast_tmax"].corr(sub["target_observed_tmax"])),
            "spearman_rho": float(rho),
            "pct_negative_bias": float((diff < 0).mean() * 100.0),
        })
    return pd.DataFrame(rows)


def compute_discrimination(ledger: pd.DataFrame) -> pd.DataFrame:
    """Compute AUROC, average precision, and marginal Wilson intervals."""
    rows = []
    scopes = [("South and West", ledger)] + [(reg, grp) for reg, grp in ledger.groupby("region", sort=False)]
    for scope, frame in scopes:
        for model, grp in frame.groupby("model", sort=False):
            high = grp["high"].to_numpy(dtype=bool)
            alert = grp["alert"].to_numpy(dtype=bool)
            onset = grp["onset"].to_numpy(dtype=bool)
            auroc, auprc = discrimination_stats(grp["score"].to_numpy(), high)
            n_high = int(high.sum())
            n_low = int((~high).sum())
            n_alert = int(alert.sum())
            n_onset = int(onset.sum())
            sens, sens_lo, sens_hi = wilson_ci(int((high & alert).sum()), n_high)
            spec, spec_lo, spec_hi = wilson_ci(int((~high & ~alert).sum()), n_low)
            ppv, ppv_lo, ppv_hi = wilson_ci(int((high & alert).sum()), n_alert)
            ocap, ocap_lo, ocap_hi = wilson_ci(int((onset & alert).sum()), n_onset)
            rows.append({
                "region": scope, "model": model, "weeks": len(grp),
                "high_weeks": n_high, "alerts": n_alert, "onsets": n_onset,
                "auroc_high_week": auroc, "auprc_high_week": auprc,
                "high_week_sensitivity": sens, "high_week_sens_ci_low": sens_lo, "high_week_sens_ci_high": sens_hi,
                "specificity": spec, "spec_ci_low": spec_lo, "spec_ci_high": spec_hi,
                "ppv": ppv, "ppv_ci_low": ppv_lo, "ppv_ci_high": ppv_hi,
                "onset_capture": ocap, "onset_ci_low": ocap_lo, "onset_ci_high": ocap_hi,
            })
    return pd.DataFrame(rows)


def audit_w92_cooccurrence(outcome: pd.DataFrame, w92_path: Path) -> pd.DataFrame:
    """Quantify co-occurring W92 artificial heat mentions across heat-season region-weeks."""
    raw = w92_path.read_text(encoding="utf-8-sig")
    criteria = raw.split('"MCD - ICD-10 Codes: AND"', 1)
    if (len(criteria) != 2 or '"MCD - ICD-10 Codes: W92 (' not in criteria[1]
            or any(code not in criteria[0] for code in (" X30", *(f"T67.{i} (" for i in range(10))))
            or '"Ten-Year Age Groups: 65-74 years; 75-84 years; 85+ years"' not in raw
            or '"Group By: Occurrence Census Region (without Puerto Rico); MMWR Year; MMWR Week"' not in raw
            or '"MMWR Year/Week: 2018; 2019; 2020; 2021; 2022; 2023; 2024"' not in raw):
        raise ValueError(f"Expected (X30 or T67) AND W92 CDC WONDER query in {w92_path}")
    codes_map = {"CENS-R1": "Northeast", "CENS-R2": "Midwest", "CENS-R3": "South", "CENS-R4": "West"}
    w92_rows = []
    with w92_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            code_week = (row.get("MMWR Week Code") or "").strip()
            if "/" not in code_week:
                continue
            yr_s, wk_s = code_week.split("/")
            yr, wk = int(yr_s), int(wk_s)
            if wk not in HEAT_SEASON:
                continue
            region = codes_map[row["Occurrence Census Region (without Puerto Rico) Code"]]
            val = row["Deaths"].strip().casefold()
            if val == "0":
                w92_status, w92_deaths = "zero", 0
            elif val.replace(",", "").isdigit():
                w92_status, w92_deaths = "observed", int(val.replace(",", ""))
            elif val == "suppressed":
                w92_status, w92_deaths = val, np.nan
            else:
                raise ValueError(f"Unexpected W92 count status for {region} {yr}/{wk}: {val}")
            w92_rows.append({"region": region, "mmwr_year": yr, "mmwr_week": wk,
                             "w92_status": w92_status, "w92_deaths": w92_deaths})
    w92_df = pd.DataFrame(w92_rows)
    merged = outcome[outcome.region.isin(REGIONS)].merge(
        w92_df, on=["region", "mmwr_year", "mmwr_week"], how="left", validate="one_to_one"
    )
    if merged["w92_status"].isna().any():
        raise ValueError("Missing W92 rows for South/West heat-season weeks.")
    return merged


def w92_exclusion_bounds(panel: pd.DataFrame) -> pd.DataFrame:
    """Bound heat counts after excluding records with a W92 co-mention."""
    total_min = panel.deaths.fillna(1).astype(int)
    total_max = panel.deaths.fillna(9).astype(int)
    overlap_min = panel.w92_deaths.fillna(1).astype(int)
    overlap_max = panel.w92_deaths.fillna(9).astype(int)
    if (not panel.status.isin(["observed", "suppressed"]).all()
            or (overlap_min > total_max).any()):
        raise ValueError("W92 co-mentions must be a subset of the classified heat counts.")
    return panel.assign(exclusion_lower=(total_min - overlap_max).clip(lower=0),
                        exclusion_upper=total_max - overlap_min)


def w92_sensitivity(outcome: pd.DataFrame, exposures: pd.DataFrame,
                    summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["region", "mmwr_year", "mmwr_week"]
    audit = w92_exclusion_bounds(audit_w92_cooccurrence(outcome, W92_SOURCE))
    affected = audit.loc[audit.w92_status.ne("zero"), keys + ["exclusion_lower", "exclusion_upper"]]
    results = [summary.drop(columns="onsets_missed").assign(scenario="baseline_mcod")]
    for bound in ("lower", "upper"):
        scenario = outcome.merge(affected[keys + [f"exclusion_{bound}"]], on=keys,
                                 how="left", validate="one_to_one")
        counts = scenario.pop(f"exclusion_{bound}").astype("Int64")
        scenario["deaths"] = counts.combine_first(scenario.deaths)
        scenario.loc[counts.notna(), "status"] = "observed"
        ledger, _, _ = evaluate(scenario.merge(exposures, on=["region", "target_week"], validate="one_to_one"))
        results.append(compare(ledger).assign(scenario=f"w92_excluded_{bound}_count_scenario"))
    return audit, pd.concat(results, ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=ARCHIVE / "nbm_weeks")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--diagnostic-partial", action="store_true",
                        help="Permit missing forecast weeks in a separate output directory.")
    args = parser.parse_args()
    if args.output.resolve() == ARCHIVE.resolve():
        parser.error("Route A must use a separate output directory from the frozen workflow.")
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
    exposures = observed.merge(forecast, on=keys, how="left", validate="one_to_one")
    dataset = outcome.merge(exposures, on=keys, validate="one_to_one")
    ledger, coverage, oos_all = evaluate(dataset, bias_correct=True, normalize_by_threshold=True)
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
    forecast_skill = compute_forecast_skill(exposures)
    discrimination = compute_discrimination(ledger)

    tables = [("model_ledger", ledger), ("model_coverage", coverage), ("model_summary", summary),
              ("models_by_region_and_season", regional), ("paired_alerts", paired_counts(ledger)),
              ("forecast_provenance", provenance), ("temperature_proxy_difference", differences),
              ("nbm_forecast_skill", forecast_skill), ("model_discrimination_metrics", discrimination),
              ("calibration_oos_scores", oos_all)]

    if W92_SOURCE.is_file():
        w92_panel, w92_summary = w92_sensitivity(outcome, exposures, summary)
        tables.extend([
            ("w92_cooccurrence_audit", w92_panel),
            ("w92_sensitivity_summary", w92_summary),
        ])

    if coverage.forecast_weeks.eq(len(HEAT_SEASON)).all():
        underlying = read_outcomes(SOURCE, years=YEARS).merge(exposures, on=keys, validate="one_to_one")
        underlying_ledger, underlying_coverage, _ = evaluate(underlying, bias_correct=True, normalize_by_threshold=True)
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
    input_meta = {
        "design_sha256": sha256(DESIGN), "mortality_sha256": sha256(MCOD_SOURCE),
        "underlying_x30_sha256": sha256(SOURCE), "evaluator_sha256": sha256(Path(__file__)),
        "expected_forecast_weeks": expected, "diagnostic_partial": args.diagnostic_partial,
        "population_sha256": sha256(POPULATION), "observed": observed_sources, "forecast": weeks,
        "methodology": "strict_oos_calibration_with_oos_nbm_bias_correction_and_threshold_normalization",
        "output_sha256": {f"{name}.tsv": sha256(args.output / f"{name}.tsv") for name, _ in tables},
    }
    if W92_SOURCE.is_file():
        input_meta["w92_audit_sha256"] = sha256(W92_SOURCE)
    (args.output / "model_inputs.json").write_text(json.dumps(input_meta, indent=2) + "\n")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
