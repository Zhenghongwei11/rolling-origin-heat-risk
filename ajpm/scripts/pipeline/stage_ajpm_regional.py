#!/usr/bin/env python3
"""Audit native regional heat mortality and compare matched exposure scales."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .ajpm_weekly_input import HEAT_SEASON, mmwr_start, parse_week, sha256
from .stage_ajpm_weekly import fit_count_risk, seasonal_terms
from .validate_ajpm_2025 import compare, label_and_alert, training_cutoffs

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/ajpm_regional"
RESULTS = ROOT / "results/ajpm_regional"
SOURCE = DATA / "wonder_x30_conus_regions_2018_2025.tsv"
POPULATION = DATA / "wonder_state_age65plus_2019.tsv"
REGION_FIELD = "Occurrence Census Region (without Puerto Rico)"
REGION_STATES = {
    "Northeast": "09 23 25 33 34 36 42 44 50",
    "Midwest": "17 18 19 20 26 27 29 31 38 39 46 55",
    "South": "01 05 10 11 12 13 21 22 24 28 37 40 45 47 48 51 54",
    "West": "04 06 08 16 30 32 35 41 49 53 56",
}
STATE_REGION = {fips: region for region, states in REGION_STATES.items() for fips in states.split()}
CODES = {f"CENS-R{i}": name for i, name in enumerate(REGION_STATES, 1)}


def read_outcomes(
    path: Path, *, years: range = range(2018, 2026), multiple_cause: bool = False
) -> pd.DataFrame:
    raw = path.read_text(encoding="utf-8-sig")
    geography = re.search(r'^"Occurrence States \(without Puerto Rico\): (.+?)^"Ten-Year Age Groups:',
                          raw, re.M | re.S)
    grouping = f'"Group By: {REGION_FIELD}; MMWR Year; MMWR Week"'
    ages = '"Ten-Year Age Groups: 65-74 years; 75-84 years; 85+ years"'
    if not geography or set(re.findall(r"\((\d{2})\)", geography.group(1))) != set(STATE_REGION):
        raise ValueError("The export must restrict deaths by occurrence to the contiguous states and DC.")
    if not all(item in raw for item in (grouping, ages)):
        raise ValueError("Unexpected region grouping or age restriction.")
    if multiple_cause:
        cause = re.search(r'^"MCD - ICD-10 Codes: (.+?)(?=^"[A-Za-z -]+:)', raw, re.M | re.S)
        codes = set(re.findall(r"\b(?:X\d{2}|T\d{2}(?:\.\d)?)\b", cause[1])) if cause else set()
        if codes != {"X30", *(f"T67.{digit}" for digit in range(10))} or " AND " in cause[1]:
            raise ValueError("Expected one multiple-cause selection for X30 or T67.0–T67.9.")
        expected_years = "; ".join(map(str, years))
        if f'"MMWR Year/Week: {expected_years}"' not in raw or re.search(r'^"UCD -', raw, re.M):
            raise ValueError("Unexpected years or underlying-cause restriction in the multiple-cause export.")
    elif '"UCD - ICD-10 Codes: X30 (Exposure to excessive natural heat)"' not in raw:
        raise ValueError("Unexpected underlying cause.")
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if not row.get("MMWR Week"):
                continue
            week = parse_week(row)
            if week is None or week[1] not in HEAT_SEASON:
                continue
            region = CODES[row[REGION_FIELD + " Code"]]
            key = (region, *week)
            if key in rows:
                raise ValueError(f"Duplicate outcome row: {key}")
            value = row["Deaths"].strip().casefold()
            if value == "suppressed":
                rows[key] = (pd.NA, "suppressed")
            elif value in {"", "not applicable", "not available"}:
                rows[key] = (pd.NA, "missing")
            elif value.replace(",", "").isdigit():
                rows[key] = (int(value.replace(",", "")), "observed")
            else:
                raise ValueError(f"Unexpected native count at {key}: {value}")
    result = pd.DataFrame(
        [(name, year, week, mmwr_start(year, week), *rows.get((name, year, week), (pd.NA, "missing")))
         for name in REGION_STATES for year in years for week in HEAT_SEASON],
        columns=["region", "mmwr_year", "mmwr_week", "target_week", "deaths", "status"],
    )
    result["deaths"] = result.deaths.astype("Int64")
    return result


def cutoff_bounds(frame: pd.DataFrame) -> tuple[int, int]:
    if frame.empty or frame.status.eq("missing").any():
        raise ValueError("Threshold calibration requires complete training outcome coverage.")
    a = frame.deaths.fillna(1).to_numpy(dtype=int)
    b = frame.deaths.fillna(9).to_numpy(dtype=int)
    return tuple(int(np.quantile(x, .90, method="higher")) for x in (a, b))


def classify(frame: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    result = frame.sort_values(["mmwr_year", "mmwr_week"]).copy()
    result["high"] = result.deaths.ge(cutoff)
    result.loc[result.status.eq("suppressed"), "high"] = False
    previous_low = ~result.high.shift().fillna(True)
    result["onset"] = result.high.fillna(False) & previous_low & result.target_week.diff().dt.days.eq(7)
    return result


def audit(outcomes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    issue = mmwr_start(2025, 18) - pd.Timedelta(hours=3)
    for region, data in outcomes.groupby("region", sort=False):
        dates = data.target_week + pd.Timedelta(days=7) + pd.DateOffset(months=9)
        last = dates.groupby(data.mmwr_year).transform("max")
        train = data[last.le(issue)]
        lower, upper = cutoff_bounds(train)
        identifiable = lower == upper and lower > 9
        test = data[data.mmwr_year.eq(2025)]
        n_exact = int(test.status.eq("observed").sum())
        n_suppressed = int(test.status.eq("suppressed").sum())
        high_weeks = starts = development_starts = pd.NA
        if identifiable:
            labels = classify(test, lower)
            high_weeks, starts = int(labels.high.sum()), int(labels.onset.sum())
            development_starts = int(classify(data[data.mmwr_year.lt(2025)], lower).onset.sum())
        rows.append({
            "region": region, "training_weeks": len(train),
            "cutoff_lower": lower, "cutoff_upper": upper, "cutoff_identified_above_9": identifiable,
            "observed_2025": n_exact, "suppressed_2025": n_suppressed,
            "missing_2025": len(HEAT_SEASON) - n_exact - n_suppressed,
            "high_weeks_2025": high_weeks, "episode_starts_2025": starts,
            "development_starts_at_2025_cutoff": development_starts,
            "passes_gate": bool(identifiable and n_exact + n_suppressed == len(HEAT_SEASON) and starts >= 2),
        })
    status = (outcomes.groupby(["region", "mmwr_year", "status"]).size().unstack(fill_value=0)
              .reindex(columns=["observed", "suppressed", "missing"], fill_value=0).reset_index())
    return pd.DataFrame(rows), status


def read_population(path: Path) -> pd.DataFrame:
    raw = path.read_text(encoding="utf-8-sig")
    required = ('"Yearly July 1st Estimates: 2019"', '"Group By: State"',
                '"Age Group: 65-69 years; 70-74 years; 75-79 years; 80-84 years; 85+ years"')
    if not all(item in raw for item in required):
        raise ValueError("Expected one state age-65+ population per state from the 2019 estimate.")
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [(row["State Code"], row["State"], int(row["Population"]))
                for row in csv.DictReader(file, delimiter="\t") if row.get("State Code") in STATE_REGION]
    weights = pd.DataFrame(rows, columns=["fips", "state", "population"])
    if (len(weights) != len(STATE_REGION) or set(weights.fips) != set(STATE_REGION)
            or weights.population.le(0).any()):
        raise ValueError("Population coverage must include all contiguous states and DC exactly once.")
    weights["region"] = weights.fips.map(STATE_REGION)
    return weights


def read_weather(
    folder: Path, weights: pd.DataFrame, *, years: range = range(2018, 2026),
    day_offsets: range = range(-7, -3),
) -> tuple[pd.DataFrame, dict[str, str]]:
    dates = {target + pd.Timedelta(days=day): target
             for year in years for week in HEAT_SEASON
             for target in [mmwr_start(year, week)] for day in day_offsets}
    months = sorted({(d.year, d.month) for d in dates})
    inputs = {}
    rows = []
    for year, month in months:
        state_file = folder / f"tmax-{year}{month:02d}-ste-scaled.csv"
        dc_file = folder / f"dc-{year}{month:02d}.csv"
        days_in_month = pd.Period(f"{year}-{month:02d}").days_in_month
        with dc_file.open(newline="", encoding="utf-8") as handle:
            dc_provenance, dc_data = list(csv.reader(handle))
        if dc_data[2] != "DC: District of Columbia":
            raise ValueError(f"Unexpected DC row: {dc_file}")
        inputs[state_file.name] = sha256(state_file)
        inputs[dc_provenance[0]] = dc_provenance[1]
        inputs[dc_file.name] = sha256(dc_file)
        with state_file.open(newline="", encoding="utf-8") as handle:
            state_rows = list(csv.reader(handle))
        for row in [*state_rows, dc_data]:
            if (int(row[3]), int(row[4]), row[5]) != (year, month, "TMAX"):
                raise ValueError(f"Mismatch in NOAA period or variable: {state_file}")
            label = "District of Columbia" if row[2] == "DC: District of Columbia" else row[2]
            for day, entry in enumerate(row[6:6 + days_in_month], start=1):
                date = pd.Timestamp(year=year, month=month, day=day)
                if date in dates:
                    temperature = float(entry)
                    if not np.isfinite(temperature) or not -70 <= temperature <= 70:
                        raise ValueError(f"Out-of-range NOAA temperature for {label} on {date}.")
                    rows.append((label, date, dates[date], temperature))
    daily = pd.DataFrame(rows, columns=["state", "date", "target_week", "tmax"])
    if (daily.duplicated(["state", "date"]).any() or set(daily.state) != set(weights.state)
            or len(daily) != len(dates) * len(weights)):
        raise ValueError("Incomplete weather coverage for the contiguous states and DC.")
    weekly = daily.groupby(["state", "target_week"], as_index=False).tmax.mean()
    return weekly.merge(weights, on="state", validate="many_to_one"), inputs


def aggregate_exposure(weather: pd.DataFrame) -> pd.DataFrame:
    weighted = weather.assign(weighted=weather.tmax * weather.population)
    national = weighted.groupby("target_week")[["weighted", "population"]].sum()
    regional = weighted.groupby(["region", "target_week"])[["weighted", "population"]].sum()
    national["conus_tmax"] = national.weighted / national.population
    regional["regional_tmax"] = regional.weighted / regional.population
    return regional[["regional_tmax"]].join(national[["conus_tmax"]], on="target_week").reset_index()


def model_scores(frame: pd.DataFrame, year: int) -> pd.DataFrame | None:
    issue = mmwr_start(year, 18) - pd.Timedelta(hours=3)
    dates = frame.target_week + pd.Timedelta(days=7) + pd.DateOffset(months=9)
    history = frame[dates.groupby(frame.mmwr_year).transform("max").le(issue)]
    if history.mmwr_year.nunique() < 2:
        return None
    lower, upper = cutoff_bounds(history)
    threshold = lower if lower == upper and lower > 9 else None
    y = history.deaths.to_numpy(dtype=float, na_value=np.nan)
    center_year = float(history.mmwr_year.mean())
    baseline = np.column_stack([seasonal_terms(history.mmwr_week), history.mmwr_year - center_year])
    weather_design = {}
    for exposure in ("regional_tmax", "conus_tmax"):
        # With fixed weights, aggregate climatology and state-local climatology commute.
        normals = history.groupby("mmwr_week")[exposure].mean()
        anomalies = history[exposure] - history.mmwr_week.map(normals)
        scale = float(anomalies.std(ddof=0)) or 1.0
        weather_design[exposure] = (normals, scale, np.column_stack([baseline, anomalies / scale]))

    outputs = []
    for row in frame[frame.mmwr_year.eq(year)].itertuples(index=False):
        features = np.r_[seasonal_terms(np.array([row.mmwr_week]))[0], year - center_year]
        fitted, prediction = fit_count_risk(baseline, features, y)
        scale = float(fitted.mean())
        models = [("season_trend", prediction)]
        for exposure, (normals, weather_scale, design) in weather_design.items():
            anomaly = (getattr(row, exposure) - normals.loc[row.mmwr_week]) / weather_scale
            _, prediction = fit_count_risk(design, np.r_[features, anomaly], y)
            models.append((exposure, prediction))
        for model, prediction in models:
            outputs.append({
                "year": year, "target_week": row.target_week, "week": row.mmwr_week,
                "issued_at_utc": row.target_week - pd.Timedelta(hours=3),
                "last_training_year": int(history.mmwr_year.max()), "training_weeks": len(history),
                "event_threshold": threshold, "model": model, "score": prediction / scale,
                "outcome_status": row.status, "observed_deaths": row.deaths,
                "high": bool(row.status == "observed" and row.deaths >= threshold)
                        if threshold is not None else pd.NA,
            })
    return pd.DataFrame(outputs)


def run_pilot(outcomes: pd.DataFrame, eligible: list[str], output: Path, data: Path) -> None:
    population = data / POPULATION.name
    weather, inputs = read_weather(data / "noaa", read_population(population))
    paired = outcomes.merge(aggregate_exposure(weather), on=["region", "target_week"], validate="one_to_one")
    ledgers = []
    summaries = []
    for region in eligible:
        frame = paired[paired.region.eq(region)]
        training = [model_scores(frame, year) for year in range(2021, 2025)]
        training = [scores for scores in training if scores is not None]
        if len(training) < 2:
            raise ValueError(f"Fewer than two gradable calibration seasons for {region}.")
        cutoff = training_cutoffs(pd.concat(training))
        test = model_scores(frame, 2025)
        if test is None or test.high.isna().any():
            raise ValueError(f"The pilot season was not gradable for {region}.")
        ledger = label_and_alert(test, cutoff).assign(region=region)
        ledgers.append(ledger)
        summaries.append(compare(ledger).assign(region=region, calibration_seasons=len(training)))
    ledger = pd.concat(ledgers, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    ledger.to_csv(output / "pilot_weekly_ledger.tsv", sep="\t", index=False)
    summary.to_csv(output / "pilot_summary.tsv", sep="\t", index=False)
    provenance = {"population_source_sha256": sha256(population), "weather_input_sha256": inputs,
                  "eligible_regions": eligible, "data_year": 2025}
    (output / "pilot_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcomes", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--pilot", action="store_true", help="Run the exploratory regional exposure comparison.")
    args = parser.parse_args()
    outcome = read_outcomes(args.outcomes)
    gate, yearly = audit(outcome)
    args.output.mkdir(parents=True, exist_ok=True)
    gate.to_csv(args.output / "outcome_feasibility.tsv", sep="\t", index=False)
    yearly.to_csv(args.output / "outcome_coverage_by_year.tsv", sep="\t", index=False)
    eligible = gate[gate.passes_gate].region.tolist()
    manifest = {"outcome_source_sha256": sha256(args.outcomes), "eligible_regions": eligible,
                "passes_regional_gate": len(eligible) >= 2}
    (args.output / "outcome_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(gate.to_string(index=False))
    if args.pilot and len(eligible) >= 2:
        run_pilot(outcome, eligible, args.output, args.outcomes.parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
