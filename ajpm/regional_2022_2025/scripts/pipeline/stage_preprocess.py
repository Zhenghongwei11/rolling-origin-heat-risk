#!/usr/bin/env python3
from __future__ import annotations

from datetime import date, timedelta
import os
from pathlib import Path

import numpy as np
import pandas as pd


def _mmwr_year_week_single(d: date) -> tuple[int, int, date]:
    """CDC MMWR week definition: week starts Sunday; week #1 has >=4 days in the calendar year."""
    week_start = d - timedelta(days=(d.weekday() + 1) % 7)  # Sunday
    week_end = week_start + timedelta(days=6)
    days_in_year: dict[int, int] = {}
    cur = week_start
    while cur <= week_end:
        days_in_year[cur.year] = days_in_year.get(cur.year, 0) + 1
        cur += timedelta(days=1)
    mmwr_year = max(days_in_year, key=lambda y: (days_in_year[y], y))
    jan4 = date(mmwr_year, 1, 4)
    first_week_start = jan4 - timedelta(days=(jan4.weekday() + 1) % 7)
    mmwr_week = ((week_start - first_week_start).days // 7) + 1
    return int(mmwr_year), int(mmwr_week), week_start


def add_mmwr_columns(date_series: pd.Series) -> pd.DataFrame:
    d = pd.to_datetime(date_series, errors="coerce").dt.date
    rows = [_mmwr_year_week_single(x) if x is not None else (np.nan, np.nan, None) for x in d]
    out = pd.DataFrame(rows, columns=["mmwr_year", "mmwr_week", "week_start"])
    out["mmwr_year"] = out["mmwr_year"].astype("Int64")
    out["mmwr_week"] = out["mmwr_week"].astype("Int64")
    out["week_start"] = pd.to_datetime(out["week_start"])
    return out


def build_weekly_climate_by_station(noaa_daily: pd.DataFrame) -> pd.DataFrame:
    df = noaa_daily.copy()
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    df = df.dropna(subset=["DATE", "TMAX", "TMIN", "STATION"]).copy()
    df["TMAX"] = pd.to_numeric(df["TMAX"], errors="coerce")
    df["TMIN"] = pd.to_numeric(df["TMIN"], errors="coerce")
    df = df.dropna(subset=["TMAX", "TMIN"]).copy()

    mmwr = add_mmwr_columns(df["DATE"])
    df = pd.concat([df.reset_index(drop=True), mmwr], axis=1)
    df = df.dropna(subset=["mmwr_year", "mmwr_week", "week_start"]).copy()

    df["hot_day_90"] = (df["TMAX"] >= 90).astype(int)
    df["extreme_day_95"] = (df["TMAX"] >= 95).astype(int)
    df["non_cooling_night"] = (df["TMIN"] >= 75).astype(int)
    df["heat_index_proxy"] = 0.7 * df["TMAX"] + 0.3 * df["TMIN"]

    grouped = df.groupby(["mmwr_year", "mmwr_week", "week_start", "STATION"], as_index=False)
    out = grouped.agg(
        station_label=("station_label", "first"),
        weight=("weight", "first"),
        heat_index_mean=("heat_index_proxy", "mean"),
        cdd90=("hot_day_90", "mean"),
        ncn=("non_cooling_night", "mean"),
        apd=("extreme_day_95", "mean"),
        n_daily_records=("DATE", "count"),
    )
    out["cdd90"] = out["cdd90"] * 7.0
    out["ncn"] = out["ncn"] * 7.0
    out["apd"] = out["apd"] * 7.0
    return out.sort_values(["mmwr_year", "mmwr_week", "STATION"]).reset_index(drop=True)


def build_weekly_climate_weighted(weekly_station: pd.DataFrame) -> pd.DataFrame:
    d = weekly_station.copy()
    d = d.dropna(subset=["weight"]).copy()
    grouped = d.groupby(["mmwr_year", "mmwr_week", "week_start"], as_index=False)
    out = grouped.apply(
        lambda g: pd.Series(
            {
                "heat_index_pwmean": np.average(g["heat_index_mean"], weights=g["weight"]),
                "cdd90_pw": np.average(g["cdd90"], weights=g["weight"]),
                "non_cooling_nights_pw": np.average(g["ncn"], weights=g["weight"]),
                "nws_advisory_days_pw": np.average(g["apd"], weights=g["weight"]),
                "n_stations": int(g["STATION"].nunique()),
                "n_daily_records": int(g["n_daily_records"].sum()),
            }
        )
    ).reset_index(drop=True)
    return out.sort_values(["mmwr_year", "mmwr_week"]).reset_index(drop=True)


def main() -> int:
    if os.environ.get("HEAT_REPRODUCE_LEGACY") != "1":
        raise SystemExit("Historical monthly-allocation preprocessing. Use make ajpm or make legacy-full-run.")
    Path("results").mkdir(parents=True, exist_ok=True)
    Path("docs").mkdir(parents=True, exist_ok=True)
    Path("results/analysis").mkdir(parents=True, exist_ok=True)

    noaa_path = Path("data/raw/noaa_daily_station.csv")
    if not noaa_path.exists():
        raise FileNotFoundError("Missing data/raw/noaa_daily_station.csv. Run fetch stage first.")

    noaa_daily = pd.read_csv(noaa_path)
    weekly_station = build_weekly_climate_by_station(noaa_daily)
    weekly_station.to_csv("results/analysis/climate_weekly_by_station.tsv", sep="\t", index=False)
    weekly_climate = build_weekly_climate_weighted(weekly_station)
    weekly_climate.to_csv("results/analysis/climate_weekly_weighted.tsv", sep="\t", index=False)

    cdc_path = Path("data/raw/cdc_weekly_outcome.csv")
    if not cdc_path.exists():
        raise FileNotFoundError("Missing data/raw/cdc_weekly_outcome.csv. Expected CDC weekly outcome snapshot.")
    cdc = pd.read_csv(cdc_path)
    cdc = cdc[cdc.get("age_group", "65plus") == "65plus"].copy()
    cdc["week_start"] = pd.to_datetime(cdc["week_start"], errors="coerce")
    mmwr_out = add_mmwr_columns(cdc["week_start"])
    cdc = pd.concat([cdc.reset_index(drop=True), mmwr_out[["mmwr_year", "mmwr_week"]]], axis=1)
    cdc["outcome_source"] = cdc["source"] if "source" in cdc.columns else "CDC_WONDER"
    cdc = cdc.dropna(subset=["mmwr_year", "mmwr_week", "outcome_rate_per_100000"]).copy()
    if "deaths" in cdc.columns and "pop_100k" not in cdc.columns:
        rate = pd.to_numeric(cdc["outcome_rate_per_100000"], errors="coerce")
        deaths = pd.to_numeric(cdc["deaths"], errors="coerce")
        population_persons = np.where(rate > 0, (deaths / rate) * 100000.0, np.nan)
        cdc["pop_100k"] = population_persons / 1000.0

    cdc_cols = ["mmwr_year", "mmwr_week", "week_start", "outcome_rate_per_100000", "outcome_source"]
    for optional_col in ["deaths", "pop_100k"]:
        if optional_col in cdc.columns:
            cdc_cols.append(optional_col)

    analysis_table = weekly_climate.merge(
        cdc[cdc_cols],
        on=["mmwr_year", "mmwr_week"],
        how="inner",
        suffixes=("", "_cdc"),
    )
    analysis_table["age_group"] = "65plus"
    analysis_cols = [
        "mmwr_year",
        "mmwr_week",
        "week_start_cdc",
        "age_group",
        "outcome_rate_per_100000",
        "heat_index_pwmean",
        "cdd90_pw",
        "non_cooling_nights_pw",
        "nws_advisory_days_pw",
        "n_stations",
        "n_daily_records",
        "outcome_source",
    ]
    analysis_cols.extend([c for c in ["deaths", "pop_100k"] if c in analysis_table.columns])
    analysis_table = analysis_table[analysis_cols].rename(columns={"week_start_cdc": "week_start"})
    analysis_table.to_csv("results/analysis/analysis_table.tsv", sep="\t", index=False)

    dataset_summary = pd.DataFrame(
        [
            {
                "dataset_id": "NOAA_GHCN_Daily",
                "sample_size": int(len(noaa_daily)),
                "ancestry_or_population": "US multi-city weighted proxy",
                "platform": "daily-summaries",
                "key_qc_metrics": "TMAX/TMIN non-null filtered",
            },
            {
                "dataset_id": "ANALYSIS_WEEKLY",
                "sample_size": int(len(analysis_table)),
                "ancestry_or_population": "US weekly",
                "platform": "MMWR-week aggregation",
                "key_qc_metrics": "weighted weekly features + CDC weekly outcome",
            },
        ]
    )
    dataset_summary.to_csv("results/dataset_summary.tsv", sep="\t", index=False)

    Path("docs/HARMONIZATION_NOTES.md").write_text(
        "# Harmonization Notes\n\n"
        "- Source climate data: NOAA daily-summaries endpoint (station-level TMAX/TMIN).\n"
        "- Temporal alignment: CDC MMWR week definition (weeks start Sunday; week #1 has >=4 days in the calendar year).\n"
        "- Weighted aggregation: station-level values weighted by fixed city proxy weights.\n"
        "- Signal construction: heat-index proxy, hot-day accumulation (>=90°F), non-cooling nights (TMIN>=75°F), advisory proxy (TMAX>=95°F days).\n"
        "- Outcome: CDC WONDER weekly mortality rates for adults 65+ (snapshot file in data/raw/).\n",
        encoding="utf-8",
    )

    print("Preprocess stage built weekly analysis table and dataset summary")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
