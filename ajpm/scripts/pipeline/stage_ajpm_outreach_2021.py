#!/usr/bin/env python3
"""Extend the historical outreach replay with a verified 2021 calibration season."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stage_ajpm_as_issued as as_issued
from . import stage_ajpm_outreach as outreach
from .stage_ajpm_regional import DATA, HEAT_SEASON, POPULATION, RESULTS, mmwr_start

YEAR = 2021
OUTPUT = RESULTS / "budget_matched_outreach_2021_calibration"
ARCHIVE = DATA / "outreach_2021"
SOURCE = outreach.SOURCE


def calendar() -> pd.DataFrame:
    return pd.DataFrame.from_records(
        [(region, mmwr_start(YEAR, week), YEAR, week)
         for region in outreach.REGIONS for week in HEAT_SEASON],
        columns=[*outreach.KEYS, "mmwr_year", "mmwr_week"],
    )


def write_table(output: Path, filename: str, frame: pd.DataFrame) -> None:
    compression = {"method": "gzip", "mtime": 0} if filename.endswith(".gz") else None
    frame.to_csv(output / filename, sep="\t", index=False, compression=compression)


def write_json(output: Path, filename: str, data: dict) -> None:
    (output / filename).write_text(json.dumps(data, indent=2) + "\n")


def forecasts(output: Path) -> pd.DataFrame:
    weights = as_issued.read_population(POPULATION)
    forecast, archive_hashes, provenance = as_issued.read_forecast(SOURCE / "nbm_weeks", weights)
    archive_hashes = {name: digest for name, digest in archive_hashes.items() if name.startswith(f"{YEAR}-")}
    if len(archive_hashes) != len(HEAT_SEASON):
        raise ValueError("The 2021 NBM archive does not cover the complete target calendar.")
    schedule = calendar()
    cutoff = schedule.target_week.min() - pd.Timedelta(hours=3)
    outcomes = as_issued.read_outcomes(as_issued.MCOD_SOURCE, years=as_issued.YEARS, multiple_cause=True)
    outcomes = outcomes.loc[outcomes.mmwr_year.lt(YEAR) & outcomes.region.isin(outreach.REGIONS)].copy()
    release = outcomes.target_week + pd.Timedelta(days=7) + pd.DateOffset(months=9)
    history = outcomes.loc[release.groupby([outcomes.region, outcomes.mmwr_year]).transform("max").le(cutoff)]
    training_years = sorted(int(year) for year in history.mmwr_year.unique())
    weather = DATA / "noaa"
    observed, observed_hashes = as_issued.read_weather(weather, weights, years=training_years, day_offsets=range(7))
    observed = as_issued.aggregate_exposure(observed).rename(columns={"regional_tmax": "target_observed_tmax"})
    prior, prior_hashes = as_issued.read_weather(weather, weights, years=[*training_years, YEAR])
    prior = as_issued.aggregate_exposure(prior).rename(columns={"regional_tmax": "prior_tmax"})
    cols = outreach.KEYS
    history = (history.merge(observed[cols + ["target_observed_tmax"]], on=cols, validate="one_to_one")
               .merge(prior[cols + ["prior_tmax"]], on=cols, validate="one_to_one"))
    if (history.status.eq("missing").any() or set(history.region) != set(outreach.REGIONS)
            or not history.groupby("region").size().eq(len(training_years) * len(HEAT_SEASON)).all()):
        raise ValueError("Incomplete eligible 2021 model training data.")
    test = schedule.merge(forecast[cols + ["regional_tmax"]], on=cols, how="left", validate="one_to_one")
    test = test.merge(prior[cols + ["prior_tmax"]], on=cols, how="left", validate="one_to_one")
    test = test.rename(columns={"regional_tmax": "forecast_tmax"})
    if test[["forecast_tmax", "prior_tmax"]].isna().any().any():
        raise ValueError("The 2021 weather inputs do not cover both regions at every cutoff.")
    scores = pd.concat([as_issued.score(rows, history.loc[history.region.eq(region)])
                        for region, rows in test.groupby("region")], ignore_index=True)
    scores = scores.loc[scores.model.eq(outreach.FORECAST), cols + ["forecast_tmax", "score"]]
    scores = scores.rename(columns={"score": "forecast_score"})
    scores["decision_utc"] = scores.target_week.dt.tz_localize("UTC") - pd.Timedelta(hours=3)
    write_table(output, "nbm_2021_scores.tsv", scores)
    write_table(output, "nbm_2021_provenance.tsv", provenance.loc[provenance.target_week.str.startswith(f"{YEAR}-")])
    write_json(output, "nbm_2021_sources.json", {
        "training_years": training_years, "first_cutoff_utc": cutoff.tz_localize("UTC").isoformat(),
        "model": outreach.FORECAST, "mortality_sha256": outreach.sha256(as_issued.MCOD_SOURCE),
        "population_sha256": outreach.sha256(POPULATION), "nbm_sha256": archive_hashes,
        "weather_sha256": observed_hashes | prior_hashes, "score_sha256": outreach.sha256(output / "nbm_2021_scores.tsv"),
        "scoring_code_sha256": outreach.sha256(Path(as_issued.__file__)),
    })
    return scores


def replay(scores: pd.DataFrame, output: Path) -> None:
    manifest = json.loads((output / "nws_2021_provenance.json").read_text())
    if not manifest["complete"]:
        raise ValueError("The 2021 NWS completeness gate has not passed.")
    for name, digest in manifest["output_sha256"].items():
        if outreach.sha256(output / name) != digest:
            raise ValueError(f"Verified NWS input changed: {name}")
    inputs = (calendar().merge(scores, on=outreach.KEYS, how="left", validate="one_to_one")
              .merge(outreach.read_nws(output), on=outreach.KEYS, how="left", validate="one_to_one"))
    if (not np.isfinite(inputs.forecast_score).all() or not inputs.scheduled_share.between(0, 1).all()
            or not inputs.decision_utc.eq(inputs.target_week.dt.tz_localize("UTC") - pd.Timedelta(hours=3)).all()):
        raise ValueError("The 44 calibration rows are not fully verified.")
    inputs = inputs.assign(candidate=inputs.scheduled_share.gt(0))
    history = outreach.historical_panel(SOURCE)
    original = outreach.historical_replay(history).loc[lambda x: x.mmwr_year.gt(2022)]
    expanded = []
    for (region, year), season in history.groupby(["region", "mmwr_year"]):
        prior = pd.concat([inputs.loc[inputs.region.eq(region)],
                           history.loc[history.region.eq(region) & history.mmwr_year.lt(year)]], ignore_index=True)
        policy = outreach.calibrate(prior)
        expanded.append(outreach.replay(season, policy).assign(calibration_years=",".join(map(str, policy["years"]))))
    expanded = pd.concat(expanded, ignore_index=True)
    tables = []
    for label, frame in (("original_2023_2024", original), ("extended_2023_2024", expanded.loc[expanded.mmwr_year.gt(2022)]),
                         ("extended_2022_2024", expanded)):
        rows = []
        for (region, year), season in frame.groupby(["region", "mmwr_year"]):
            row = outreach.summarize(season)
            rows.append(row | {"comparison": label, "region": region, "season": year,
                               "nws_budget_candidate_ceiling": min(row["candidate_starts"], row["nws_only_slots"])})
        tables.append(outreach.summarize(frame) | {"comparison": label, "region": "South and West", "season": "pooled",
                                                   "nws_budget_candidate_ceiling": sum(row["nws_budget_candidate_ceiling"] for row in rows)})
        tables.extend(rows)
    write_table(output, "calibration_2021.tsv", inputs)
    write_table(output, "decisions.tsv", expanded)
    write_table(output, "summary.tsv", pd.DataFrame(tables))
    write_json(output, "replay_provenance.json", {
        "calibration_year": YEAR, "evaluation_years": [2022, 2023, 2024], "cap_per_region_season": outreach.CAP,
        "input_sha256": {str(path.relative_to(RESULTS)): outreach.sha256(path) for path in (
            SOURCE / "model_ledger.tsv", SOURCE / "nws_weekly_population.tsv", SOURCE / "nws_weekly_notice_ledger.tsv.gz",
            output / "nws_2021_provenance.json", output / "nbm_2021_sources.json")},
        "output_sha256": {name: outreach.sha256(output / name) for name in ("calibration_2021.tsv", "decisions.tsv", "summary.tsv")},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("forecasts", "replay"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores = forecasts(OUTPUT)
    if args.stage == "replay":
        replay(scores, OUTPUT)


if __name__ == "__main__":
    main()
