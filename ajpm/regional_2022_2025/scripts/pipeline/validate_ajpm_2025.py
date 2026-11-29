#!/usr/bin/env python3
"""Freeze and reproduce the AJPM 2025 temporal validation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .ajpm_weekly_input import read_wonder_weekly, sha256
from .stage_ajpm_weekly import OBSERVED, ROOT, fit_count_risk, seasonal_terms
from .stage_preprocess import build_weekly_climate_by_station, build_weekly_climate_weighted

CHANGE = ROOT / "openspec/changes/update-ajpm-weekly-heat-warning"
RAW = ROOT / "data/raw"
RESULTS = ROOT / "results/ajpm/validation_2025"
DEVELOPMENT_MORTALITY = RAW / "ajpm/wonder_x30_65plus_mmwr_week.tsv"
DEVELOPMENT_WEATHER = RAW / "noaa_daily_station.csv"
VALIDATION_MORTALITY = RAW / "ajpm/wonder_x30_65plus_mmwr_week_2025.tsv"
VALIDATION_WEATHER = RAW / "ajpm/noaa_daily_station_2025.csv"
CAP = 3
WEEKS = 22


def weather_before_cutoff(path: Path, stations: set[str]) -> pd.DataFrame:
    daily = pd.read_csv(path, parse_dates=["DATE"])
    if set(daily.STATION) != stations or daily.duplicated(["STATION", "DATE"]).any():
        raise ValueError("Weather requires the same six stations with unique daily records.")
    days = daily[daily.DATE.dt.dayofweek.isin([6, 0, 1, 2])]
    weekly = build_weekly_climate_by_station(days)
    weekly = weekly[weekly.n_daily_records.eq(4)]
    composite = build_weekly_climate_weighted(weekly)
    result = composite[composite.n_stations.eq(len(stations))][["week_start", "heat_index_pwmean"]].copy()
    result["target_week"] = result.pop("week_start") + pd.Timedelta(weeks=1)
    return result.rename(columns={"heat_index_pwmean": OBSERVED})


def join_weather(counts: pd.DataFrame, path: Path, stations: set[str]) -> pd.DataFrame:
    return counts.merge(weather_before_cutoff(path, stations), on="target_week", how="left", validate="one_to_one")


def score_season(development: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    year = int(targets.mmwr_year.iloc[0])
    first_issue = targets.target_week.min() - pd.Timedelta(hours=3)
    eligible = development.target_week + pd.Timedelta(days=7) + pd.DateOffset(months=9)
    last_by_year = eligible.groupby(development.mmwr_year).transform("max")
    history = development.loc[development.mmwr_year.lt(year) & last_by_year.le(first_issue)].copy()
    history = history[history.status.isin(["observed", "suppressed"])].dropna(subset=[OBSERVED])
    history = history[history.groupby("mmwr_year").mmwr_week.transform("size").eq(WEEKS)]
    if history.mmwr_year.nunique() < 2:
        raise ValueError(f"Insufficient completed training seasons for {year}.")
    y = history.deaths.to_numpy(dtype=float, na_value=np.nan)
    threshold = int(np.quantile(np.where(np.isfinite(y), y, 9), 0.9, method="higher"))
    if threshold <= 9:
        raise ValueError("The high-mortality threshold overlaps the suppressed interval.")
    center_year = float(history.mmwr_year.mean())
    base = np.column_stack([seasonal_terms(history.mmwr_week), history.mmwr_year - center_year])
    heat_mean, heat_sd = history[OBSERVED].mean(), history[OBSERVED].std(ddof=0)
    heat_sd = heat_sd or 1.0
    modeled = np.column_stack([base, (history[OBSERVED] - heat_mean) / heat_sd])
    available = targets[targets.status.isin(["observed", "suppressed"])].dropna(subset=[OBSERVED]).copy()
    out = []
    for row in available.itertuples(index=False):
        predictors = np.r_[seasonal_terms(np.array([row.mmwr_week]))[0], year - center_year]
        _, seasonal = fit_count_risk(base, predictors, y)
        _, weather = fit_count_risk(modeled, np.r_[predictors, (getattr(row, OBSERVED) - heat_mean) / heat_sd], y)
        for model, pred in (("season_trend", seasonal), ("season_trend_weather", weather)):
            out.append({
                "year": year, "target_week": row.target_week, "week": row.mmwr_week,
                "issued_at_utc": row.target_week - pd.Timedelta(hours=3),
                "last_training_year": int(history.mmwr_year.max()), "training_weeks": len(history),
                "event_threshold": threshold, "model": model, "score": pred / threshold,
                "outcome_status": row.status, "observed_deaths": row.deaths,
                "high": bool(row.status == "observed" and row.deaths >= threshold),
            })
    return pd.DataFrame(out)


def label_and_alert(scores: pd.DataFrame, cutoffs: dict[str, float]) -> pd.DataFrame:
    pieces = []
    for (_, model), frame in scores.groupby(["year", "model"], sort=False):
        frame = frame.sort_values("target_week").copy()
        preceding_low = ~frame.high.shift(fill_value=True) & frame.week.diff().eq(1)
        frame["onset"] = frame.high & preceding_low
        frame["cutoff"] = cutoffs[model]
        eligible = frame.score.ge(cutoffs[model])
        frame["alert"] = eligible & eligible.cumsum().le(CAP)
        pieces.append(frame)
    return pd.concat(pieces, ignore_index=True)


def training_cutoffs(scores: pd.DataFrame) -> dict[str, float]:
    cutoffs = {}
    for model, frame in scores.groupby("model"):
        values = np.sort(frame.score.to_numpy())
        max_alerts = (CAP * len(values)) // WEEKS
        cutoffs[model] = float(np.nextafter(values[-(max_alerts + 1)], np.inf))
    return cutoffs


def compare(ledger: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, p in ledger.groupby("model"):
        rows.append({
            "model": model, "weeks": len(p), "high_weeks": int(p.high.sum()),
            "episodes_with_known_onset": int(p.onset.sum()), "alerts": int(p.alert.sum()),
            "onsets_captured": int((p.onset & p.alert).sum()),
            "high_weeks_alerted": int((p.high & p.alert).sum()),
            "other_high_week_alerts": int((p.high & ~p.onset & p.alert).sum()),
            "false_alerts": int((~p.high & p.alert).sum()),
        })
    return pd.DataFrame(rows)


def verdict(summary: pd.DataFrame) -> str:
    base, weather = summary.set_index("model").loc[["season_trend", "season_trend_weather"]].to_dict("records")
    if weather["episodes_with_known_onset"] == 0:
        return "inconclusive_no_identifiable_onsets"
    if (weather["onsets_captured"] > base["onsets_captured"] and
            weather["alerts"] <= base["alerts"] + 1 and weather["false_alerts"] <= base["false_alerts"]):
        return "replicated_under_locked_rule"
    return "not_replicated_under_locked_rule"


def protocol_fingerprints() -> dict[str, str]:
    paths = (
        CHANGE / "design.md", Path(__file__),
        ROOT / "scripts/pipeline/ajpm_weekly_input.py",
        ROOT / "scripts/pipeline/stage_ajpm_weekly.py",
        ROOT / "scripts/pipeline/stage_analysis.py",
        ROOT / "scripts/pipeline/stage_preprocess.py",
        DEVELOPMENT_MORTALITY, DEVELOPMENT_WEATHER,
    )
    return {str(p.resolve().relative_to(ROOT)): sha256(p) for p in paths}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["development", "freeze", "evaluate"])
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    lock_path = RESULTS / "protocol_lock.json"
    if args.phase == "freeze":
        if VALIDATION_MORTALITY.exists():
            raise ValueError("Validation mortality already exists. The protocol cannot be frozen after acquisition.")
        payload = {"locked_at_utc": datetime.now(timezone.utc).isoformat(), "sha256": protocol_fingerprints()}
        with lock_path.open("x", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
            file.write("\n")
        print(f"Protocol lock saved to {lock_path}")
        return 0

    stations = set(pd.read_csv(DEVELOPMENT_WEATHER, usecols=["STATION"]).STATION)
    if len(stations) != 6:
        raise ValueError("The locked predictor requires exactly six stations.")
    history = join_weather(read_wonder_weekly(DEVELOPMENT_MORTALITY, 2018, 2024), DEVELOPMENT_WEATHER, stations)
    development = pd.concat([score_season(history, history[history.mmwr_year.eq(year)]) for year in range(2021, 2025)])
    cutoffs = training_cutoffs(development)
    if args.phase == "development":
        print(compare(label_and_alert(development, cutoffs)).to_string(index=False))
        return 0

    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    if locked["sha256"] != protocol_fingerprints():
        raise ValueError("A locked input changed. Restore the locked protocol and inputs before evaluation.")
    targets = join_weather(read_wonder_weekly(VALIDATION_MORTALITY, 2025, 2025), VALIDATION_WEATHER, stations)
    cover = {
        "target_weeks": len(targets),
        "classifiable_outcome_weeks": int(targets.status.isin(["observed", "suppressed"]).sum()),
        "weather_weeks": int(targets[OBSERVED].notna().sum()),
        "outcome_snapshot_sha256": sha256(VALIDATION_MORTALITY),
        "weather_snapshot_sha256": sha256(VALIDATION_WEATHER),
    }
    if any(cover[k] != WEEKS for k in ("target_weeks", "classifiable_outcome_weeks", "weather_weeks")):
        status = json.dumps({**cover, "verdict": "inconclusive_coverage"}, indent=2)
        (RESULTS / "validation.json").write_text(status + "\n", encoding="utf-8")
        print(status)
        return 1

    scored = score_season(history, targets)
    ledger = label_and_alert(scored, cutoffs)
    summary = compare(ledger)
    cover["verdict"] = verdict(summary)
    cover["cutoffs"] = cutoffs
    ledger.to_csv(RESULTS / "weekly_ledger.tsv", sep="\t", index=False)
    summary.to_csv(RESULTS / "summary.tsv", sep="\t", index=False)
    (RESULTS / "validation.json").write_text(json.dumps(cover, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(cover["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
