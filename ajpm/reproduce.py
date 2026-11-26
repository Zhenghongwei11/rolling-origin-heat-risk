#!/usr/bin/env python3
"""Reproduce the weekly heat study tables from the archived aggregate inputs."""

from __future__ import annotations

from io import StringIO
import json
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from scripts.pipeline import prepare_ajpm_outreach as preparation
from scripts.pipeline import stage_ajpm_as_issued as regional
from scripts.pipeline import stage_ajpm_outreach as outreach
from scripts.pipeline import stage_ajpm_weekly as national
from scripts.pipeline import validate_ajpm_2025 as validation
from scripts.pipeline.ajpm_weekly_input import sha256


ROOT = Path(__file__).resolve().parent
US = ROOT / "results/ajpm"
REGIONAL = ROOT / "results/ajpm_regional"
HISTORICAL = REGIONAL / "as_issued"
CALIBRATION = REGIONAL / "budget_matched_outreach_2021_calibration"
FROZEN = REGIONAL / "budget_matched_outreach"


def read(path: Path, dates: tuple[str, ...] = ()) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", parse_dates=list(dates), float_precision="round_trip")


def verify_result(result: pd.DataFrame, expected: Path) -> None:
    reference = read(expected)
    # Normalize timestamps and nullable values through the same table format as the archive.
    observed = pd.read_csv(StringIO(result.to_csv(sep="\t", index=False)), sep="\t", float_precision="round_trip")
    assert_frame_equal(observed[reference.columns], reference, check_dtype=False, rtol=1e-8, atol=1e-10)


def run_national() -> None:
    history = read(US / "weekly_outcomes.tsv", ("target_week", "label_eligible_at_utc"))
    weather_path = ROOT / "data/raw/noaa_daily_station.csv"
    weather = national.read_observed_weather(weather_path)
    ledger_rows = []
    for horizon in (1, 2, 3):
        frame = history.assign(
            horizon_weeks=horizon,
            observed_week=history.target_week - pd.Timedelta(weeks=horizon),
            issue_at_utc=(history.target_week - pd.Timedelta(weeks=horizon - 1)
                          + pd.Timedelta(hours=12)).dt.tz_localize("UTC"),
        ).merge(weather, on="observed_week", how="left", validate="many_to_one")
        ledger_rows.extend(national.backtest(frame, "observed_weather", [national.OBSERVED], 2021))
    ledger = pd.DataFrame(ledger_rows)
    verify_result(ledger, US / "backtest_ledger.tsv")
    verify_result(national.summarize(ledger), US / "benchmark_summary.tsv")
    verify_result(national.summarize(ledger, by_season=True), US / "benchmark_by_season.tsv")
    print("Table 1: refit the national benchmark across all three horizons.")

    folder = US / "validation_2025"
    locked = json.loads((folder / "protocol_lock.json").read_text())
    for name, expected in locked["sha256"].items():
        if name in ("data/raw/ajpm/wonder_x30_65plus_mmwr_week.tsv",
                    "openspec/changes/update-ajpm-weekly-heat-warning/design.md"):
            continue  # Original restricted snapshot and internal protocol document recorded for provenance.
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Locked artifact changed: {name}")

    stations = set(pd.read_csv(weather_path, usecols=["STATION"]).STATION)
    history = validation.join_weather(history, weather_path, stations)
    development = pd.concat([
        validation.score_season(history, history[history.mmwr_year.eq(year)]) for year in range(2021, 2025)
    ])
    cutoff = validation.training_cutoffs(development)
    outcomes = read(folder / "outcomes.tsv", ("target_week",))
    weather_path = ROOT / "data/raw/ajpm/noaa_daily_station_2025.csv"
    expected = json.loads((folder / "validation.json").read_text())
    if sha256(weather_path) != expected["weather_snapshot_sha256"]:
        raise ValueError("The 2025 weather snapshot differs from the recorded fingerprint.")
    targets = validation.join_weather(outcomes, weather_path, stations)
    paired = validation.label_and_alert(validation.score_season(history, targets), cutoff)
    summary = validation.compare(paired)
    verify_result(paired, folder / "weekly_ledger.tsv")
    verify_result(summary, folder / "summary.tsv")
    if validation.verdict(summary) != expected["verdict"]:
        raise ValueError("The reproduced 2025 verdict differs from the archive.")
    print("Table 2 (national): reapplied the locked 2025 rule and reproduced its verdict.")


def run_regional() -> None:
    training_panel = read(HISTORICAL / "model_panel.tsv", ("target_week",))
    training_panel["deaths"] = training_panel.deaths.astype("Int64")
    ledger, coverage = regional.evaluate(training_panel)
    verify_result(ledger, HISTORICAL / "model_ledger.tsv")
    verify_result(coverage, HISTORICAL / "model_coverage.tsv")
    observed = ledger.loc[ledger.model.eq(outreach.FORECAST)].copy()
    warning = outreach.read_nws(HISTORICAL)
    panel = observed.rename(columns={"score": "forecast_score"}).merge(warning, on=outreach.KEYS,
                                                                         validate="one_to_one")
    panel = outreach.qualify_weeks(panel.rename(columns={"onset": "archived_onset"}))
    if not panel.onset.fillna(False).eq(panel.archived_onset).all():
        raise ValueError("Episode starts differ from the archived model ledger.")

    warning_rows = panel.assign(model="nws_action_at_cutoff", alert=panel.candidate)
    baseline = pd.concat([ledger, warning_rows], ignore_index=True)
    seasons = [validation.compare(rows).assign(region=region, year=str(season))
               for (region, season), rows in baseline.groupby(["region", "mmwr_year"])]
    summary = pd.concat([validation.compare(baseline).assign(region="South and West", year="2022–2024"),
                         *seasons], ignore_index=True)
    summary = summary.rename(columns={"false_alerts": "alerts_in_low_mortality_weeks"})
    summary["onsets_missed"] = summary.episodes_with_known_onset - summary.onsets_captured
    verify_result(summary, HISTORICAL / "nws_paired_summary.tsv")
    print("Table 2 (regional): refit the temperature models and matched archived NWS coverage.")

    calibration = read(CALIBRATION / "calibration_2021.tsv", ("target_week",))
    original = outreach.historical_replay(panel)
    decisions = []
    for (region, season), rows in panel.groupby(["region", "mmwr_year"]):
        history = pd.concat([calibration.loc[calibration.region.eq(region)],
                             panel.loc[panel.region.eq(region) & panel.mmwr_year.lt(season)]], ignore_index=True)
        policy = outreach.calibrate(history)
        decisions.append(outreach.replay(rows, policy).assign(calibration_years=",".join(map(str, policy["years"]))))
    decisions = pd.concat(decisions, ignore_index=True)
    verify_result(decisions, CALIBRATION / "decisions.tsv")
    comparison = []
    for label, rows in (("original_2023_2024", original.loc[original.mmwr_year.gt(2022)]),
                        ("extended_2023_2024", decisions.loc[decisions.mmwr_year.gt(2022)]),
                        ("extended_2022_2024", decisions)):
        per_season = []
        for (region, year), weeks in rows.groupby(["region", "mmwr_year"]):
            measures = outreach.summarize(weeks)
            per_season.append(measures | {"comparison": label, "region": region, "season": year,
                                         "nws_budget_candidate_ceiling": min(measures["candidate_starts"],
                                                                             measures["nws_only_slots"])})
        comparison.append(outreach.summarize(rows) | {"comparison": label, "region": "South and West",
                              "season": "pooled", "nws_budget_candidate_ceiling":
                              sum(row["nws_budget_candidate_ceiling"] for row in per_season)})
        comparison.extend(per_season)
    verify_result(pd.DataFrame(comparison), CALIBRATION / "summary.tsv")
    print("Table 3: replayed the original and expanded historical outreach calibrations.")


def run_frozen() -> None:
    folder = FROZEN / "prediction_2026"
    source = ROOT / "protocols/validation-lock.json"
    provenance = json.loads((folder / "provenance.json").read_text())
    if provenance["outcome_columns_exported"] or sha256(source) != provenance["validation_lock_sha256"]:
        raise ValueError("Unexpected outcome information or a changed 2026 protocol lock.")
    lock = json.loads(source.read_text())
    forecasts = read(folder / "forecast_inputs.tsv", ("target_week", "decision_utc"))
    weather = preparation.frozen_predictions(forecasts.drop(columns="forecast_score"), lock)
    verify_result(weather, folder / "forecast_inputs.tsv")
    warnings = outreach.read_nws(FROZEN / "nws_2026")
    decisions, coverage = preparation.decide(weather, warnings, lock)
    verify_result(decisions, folder / "frozen_decisions.tsv")
    verify_result(coverage, folder / "decision_input_coverage.tsv")
    if len(decisions) != 44 or set(decisions) & {"deaths", "onset", "high", "status"}:
        raise ValueError("The release must contain 44 outcome-free 2026 decisions.")
    print("2026: verified 44 frozen decisions without mortality outcomes.")


if __name__ == "__main__":
    run_national()
    run_regional()
    run_frozen()
