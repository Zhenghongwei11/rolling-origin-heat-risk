#!/usr/bin/env python3
"""Prepare frozen heat-outreach inputs and decisions without mortality outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ajpm_weekly_input import HEAT_SEASON, mmwr_start, sha256
from .lock_ajpm_outreach import ARCHIVE_AUDIT, LOCK, predict, verify
from .stage_ajpm_as_issued import LEADS
from .stage_ajpm_outreach import KEYS, OUT, REGIONS, SOURCE, qualify_weeks, read_nws, replay
from .stage_ajpm_regional import POPULATION, aggregate_exposure, read_population

DEVELOPMENT_YEARS = (2022, 2023, 2024)


def target_calendar(years: tuple[int, ...]) -> pd.DataFrame:
    calendar = pd.DataFrame(
        [(region, year, week, mmwr_start(year, week)) for region in REGIONS for year in years for week in HEAT_SEASON],
        columns=["region", "mmwr_year", "mmwr_week", "target_week"],
    )
    calendar["decision_utc"] = calendar.target_week.dt.tz_localize("UTC") - pd.Timedelta(hours=3)
    return calendar


def weekly_forecasts(calendar: pd.DataFrame, folder: Path) -> tuple[pd.DataFrame, dict]:
    weights = read_population(POPULATION)
    archive = json.loads(ARCHIVE_AUDIT.read_text())
    audited_timestamps = {row["key"]: pd.Timestamp(row["archive_timestamp"]) for row in archive["nbm_fields"]
                          if row["verified"]}
    historical_hashes = json.loads((SOURCE / "model_inputs.json").read_text())["forecast"]
    reference_name = "2022-05-01.json"
    reference_path = SOURCE / "nbm_weeks" / reference_name
    if sha256(reference_path) != historical_hashes[reference_name]:
        raise ValueError("The historical forecast grid reference differs from its archived fingerprint.")
    reference = json.loads(reference_path.read_text())
    rows, fingerprints = [], {}
    for target in sorted(calendar.target_week.unique()):
        path = folder / f"{target.date().isoformat()}.json"
        if not path.is_file():
            continue
        fingerprints[path.name] = sha256(path)
        if target.year in DEVELOPMENT_YEARS and fingerprints[path.name] != historical_hashes[path.name]:
            raise ValueError(f"A historical forecast reduction changed: {path}.")
        record = json.loads(path.read_text())
        cycle = target.tz_localize("UTC") - pd.Timedelta(hours=12)
        decision = target.tz_localize("UTC") - pd.Timedelta(hours=3)
        if (record["target_week"] != target.date().isoformat() or pd.Timestamp(record["cycle_utc"]) != cycle
                or record["temperature_unit"] != "C" or set(record["state_means"]) != set(weights.fips)
                or any(record[key] != reference[key] for key in ("boundary_sha256", "forecast_grid_sha256"))
                or [item["lead_hours"] for item in record["inputs"]] != LEADS):
            raise ValueError(f"Incomplete or incompatible forecast reduction: {path}.")
        for item in record["inputs"]:
            lead = item["lead_hours"]
            key = f"blend.{cycle:%Y%m%d}/12/core/blend.t12z.core.f{lead:03d}.co.grib2"
            archived = pd.Timestamp(item["archive_timestamp"])
            if (item["key"] != key or not cycle <= archived <= decision or item["minimum_state_area_coverage"] < .95
                    or len(item["sha256"]) != 64 or not 0 <= item["byte_start"] <= item["byte_end"]
                    or (target.year == archive["completed_heat_season"] and audited_timestamps.get(key) != archived)):
                raise ValueError(f"Forecast field differs from the archived key, cutoff, or coverage: {path}.")
        rows.extend((target, fips, temperature) for fips, temperature in record["state_means"].items())
    if not rows:
        raise ValueError(f"No forecast reductions for the requested calendar in {folder}.")
    weather = pd.DataFrame(rows, columns=["target_week", "fips", "tmax"])
    if not weather.tmax.between(-70, 70).all():
        raise ValueError("Forecast temperatures are outside the expected Celsius range.")
    regional = aggregate_exposure(weather.merge(weights, on="fips", validate="many_to_one"))
    return regional.rename(columns={"regional_tmax": "forecast_tmax"})[KEYS + ["forecast_tmax"]], fingerprints


def frozen_predictions(frame: pd.DataFrame, lock: dict) -> pd.DataFrame:
    results = []
    for region, rows in frame.groupby("region", sort=True):
        model = lock["regions"][region]["model"]
        score = predict(rows, model)
        if not np.isfinite(score[rows.forecast_tmax.notna()]).all():
            raise ValueError(f"Invalid frozen forecast scores for {region}.")
        results.append(rows.assign(forecast_score=score))
    return pd.concat(results, ignore_index=True)


def decide(predictions: pd.DataFrame, nws: pd.DataFrame, lock: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    inputs = predictions.merge(nws, on=KEYS, how="left", validate="one_to_one")
    if any(field in inputs for field in ("deaths", "high", "onset", "status")):
        raise ValueError("The prediction ledger accepts only decision inputs.")
    inputs = qualify_weeks(inputs.assign(high=pd.NA)).drop(columns=["high", "onset"])
    dates = []
    decisions = []
    for (region, year), season in inputs.groupby(["region", "mmwr_year"], sort=True):
        coverage = int(season.common_inputs.sum())
        dates.append({"region": region, "mmwr_year": int(year), "common_input_weeks": coverage,
                      "forecast_input_weeks": int(season.forecast_available.sum()),
                      "nws_input_weeks": int(season.nws_available.sum()), "target_weeks": len(HEAT_SEASON)})
        if coverage == len(HEAT_SEASON):
            decisions.append(replay(season, lock["regions"][region]["policy"]))
    ledger = pd.concat(decisions, ignore_index=True) if decisions else pd.DataFrame()
    return ledger, pd.DataFrame(dates)


def prepare(years: tuple[int, ...], forecast: Path, nws: Path | None, output: Path) -> None:
    lock = json.loads(LOCK.read_text())
    verify(lock)
    if years != DEVELOPMENT_YEARS and any(year not in lock["independent_years"] for year in years):
        raise ValueError("Years must match the dry-run period or the locked validation window.")
    calendar = target_calendar(years)
    temperature, hashes = weekly_forecasts(calendar, forecast)
    predictions = frozen_predictions(calendar.merge(temperature, on=KEYS, how="left", validate="one_to_one"), lock)
    tables = {"forecast_inputs.tsv": predictions}
    nws_hashes = None
    if nws is not None:
        nws_hashes = {name: sha256(nws / name) for name in ("nws_weekly_population.tsv", "nws_weekly_notice_ledger.tsv.gz")}
        if years != DEVELOPMENT_YEARS:
            notice_manifest = json.loads((nws / "nws_provenance.json").read_text())
            if (years != (notice_manifest["year"],) or notice_manifest["all_region_weeks"] != len(calendar)
                    or any(value != notice_manifest["output_sha256"].get(name) for name, value in nws_hashes.items())):
                raise ValueError("Validation warning coverage differs from its dated archive replay manifest.")
        ledger, coverage = decide(predictions, read_nws(nws), lock)
        tables["decision_input_coverage.tsv"] = coverage
        if not ledger.empty:
            tables["frozen_decisions.tsv"] = ledger
    output.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(output / name, sep="\t", index=False)
    manifest = {"years": years, "validation_lock_sha256": sha256(LOCK), "forecast_reduction_sha256": hashes,
                "nws_inputs_sha256": nws_hashes, "rows_with_forecasts": int(predictions.forecast_tmax.notna().sum()),
                "outcome_columns_exported": [], "output_sha256": {name: sha256(output / name) for name in tables}}
    (output / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int)
    parser.add_argument("--forecast", type=Path)
    parser.add_argument("--nws", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.year and not args.forecast:
        parser.error("Supply the separate forecast reductions for the validation year.")
    prepare((args.year,) if args.year else DEVELOPMENT_YEARS,
            args.forecast or SOURCE / "nbm_weeks", args.nws if args.year else args.nws or SOURCE, args.output)


if __name__ == "__main__":
    main()
