#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_cdc_wonder import fetch_x30_weekly

NOAA_DAILY_URL = "https://www.ncei.noaa.gov/access/services/data/v1"

STATIONS = [
    {"station": "USW00094728", "label": "New York", "weight": 0.26},
    {"station": "USW00012960", "label": "Houston", "weight": 0.21},
    {"station": "USW00023174", "label": "Los Angeles", "weight": 0.20},
    {"station": "USW00094846", "label": "Chicago", "weight": 0.16},
    {"station": "USW00013874", "label": "Atlanta", "weight": 0.10},
    {"station": "USW00024233", "label": "Seattle", "weight": 0.07},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_tsv(path: Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = header + "\n" + "\n".join(rows) + ("\n" if rows else "")
    path.write_text(content, encoding="utf-8")


def fetch_noaa_station(station_id: str, start_date: str, end_date: str) -> pd.DataFrame:
    params = {
        "dataset": "daily-summaries",
        "stations": station_id,
        "startDate": start_date,
        "endDate": end_date,
        "dataTypes": "TMAX,TMIN",
        "includeAttributes": "false",
        "units": "standard",
        "format": "json",
    }
    response = requests.get(NOAA_DAILY_URL, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        return pd.DataFrame(columns=["DATE", "STATION", "TMAX", "TMIN"])

    df = pd.DataFrame(payload)
    if df.empty:
        return pd.DataFrame(columns=["DATE", "STATION", "TMAX", "TMIN"])

    for col in ["DATE", "STATION", "TMAX", "TMIN"]:
        if col not in df.columns:
            df[col] = pd.NA
    return df[["DATE", "STATION", "TMAX", "TMIN"]]


def fetch_noaa_station_chunked(station_id: str, start_year: int, end_year: int) -> pd.DataFrame:
    chunk_size = 5
    frames = []
    for yr in range(start_year, end_year + 1, chunk_size):
        chunk_end = min(yr + chunk_size - 1, end_year)
        try:
            df_chunk = fetch_noaa_station(station_id, f"{yr}-01-01", f"{chunk_end}-12-31")
            if not df_chunk.empty:
                frames.append(df_chunk)
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["DATE", "STATION", "TMAX", "TMIN"])


def main() -> int:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    start_year = 1999
    end_year = 2024
    start_date = f"{start_year}-01-01"
    end_date = f"{end_year}-12-31"

    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # If a snapshot is already present (e.g., for reviewer-facing reproducibility),
    # avoid re-fetching CDC WONDER by default. This keeps the pipeline runnable
    # without interactive downloads or brittle web scraping.
    snapshot_outcome_path = raw_dir / "cdc_weekly_outcome.csv"
    snapshot_noaa_path = raw_dir / "noaa_daily_station.csv"

    station_frames: list[pd.DataFrame] = []
    retrieval_rows: list[str] = []

    if snapshot_noaa_path.exists():
        print("Found snapshot data/raw/noaa_daily_station.csv — skipping NOAA fetch.")
        noaa_path = snapshot_noaa_path
        noaa_raw = pd.read_csv(noaa_path)
    else:
        for station in STATIONS:
            station_id = station["station"]
            try:
                df_station = fetch_noaa_station_chunked(station_id, start_year, end_year)
                df_station["station_label"] = station["label"]
                df_station["weight"] = station["weight"]
                station_frames.append(df_station)
                retrieval_rows.append(
                    f"NOAA_GHCN_Daily:{station_id}\t{now}\t{NOAA_DAILY_URL}\tdaily-summaries\tNA\t{len(df_station)}"
                )
            except Exception as e:
                retrieval_rows.append(
                    f"NOAA_GHCN_Daily:{station_id}\t{now}\t{NOAA_DAILY_URL}\terror:{str(e).replace(chr(9), ' ').replace(chr(10), ' ')}\tNA\t0"
                )

        if not station_frames:
            raise RuntimeError("NOAA fetch failed for all stations; cannot continue.")

        noaa_raw = pd.concat(station_frames, ignore_index=True)
        noaa_raw["DATE"] = pd.to_datetime(noaa_raw["DATE"], errors="coerce")
        noaa_raw = noaa_raw.dropna(subset=["DATE"]).copy()
        noaa_raw["TMAX"] = pd.to_numeric(noaa_raw["TMAX"], errors="coerce")
        noaa_raw["TMIN"] = pd.to_numeric(noaa_raw["TMIN"], errors="coerce")

        noaa_path = raw_dir / "noaa_daily_station.csv"
        noaa_raw.to_csv(noaa_path, index=False)

    outcome_weekly_path = raw_dir / "cdc_weekly_outcome.csv"
    if snapshot_outcome_path.exists():
        print("Found snapshot data/raw/cdc_weekly_outcome.csv — skipping CDC WONDER fetch.")
        wonder_source = "SNAPSHOT"
        outcome_weekly = pd.read_csv(snapshot_outcome_path)
        if "mmwr_year" not in outcome_weekly.columns and "iso_year" in outcome_weekly.columns:
            outcome_weekly["mmwr_year"] = outcome_weekly["iso_year"]
        if "mmwr_week" not in outcome_weekly.columns and "iso_week" in outcome_weekly.columns:
            outcome_weekly["mmwr_week"] = outcome_weekly["iso_week"]
        n_outcome = len(outcome_weekly)
    else:
        print("Fetching CDC WONDER X30 weekly outcome data...")
        outcome_df, wonder_source = fetch_x30_weekly(raw_dir)

        outcome_weekly = (
            outcome_df.groupby(["mmwr_year", "mmwr_week"], as_index=False)
            .agg(
                deaths=("deaths", "sum"),
                outcome_rate_per_100000=("outcome_rate_per_100000", "mean"),
            )
            .assign(age_group="65plus", source=wonder_source)
        )
    def _mmwr_week_start(row: pd.Series) -> pd.Timestamp:
        approx = pd.Timestamp(int(row["mmwr_year"]), 1, 1) + pd.Timedelta(weeks=int(row["mmwr_week"]) - 1)
        sunday = approx - pd.Timedelta(days=(approx.weekday() + 1) % 7)
        return sunday

    if "week_start" not in outcome_weekly.columns:
        outcome_weekly["week_start"] = outcome_weekly.apply(_mmwr_week_start, axis=1)
    outcome_weekly["iso_year"] = outcome_weekly["mmwr_year"]
    outcome_weekly["iso_week"] = outcome_weekly["mmwr_week"]

    outcome_cols = ["week_start", "iso_year", "iso_week", "age_group",
                    "deaths", "outcome_rate_per_100000", "source"]
    if not snapshot_outcome_path.exists():
        outcome_weekly[outcome_cols].to_csv(outcome_weekly_path, index=False)
        n_outcome = len(outcome_weekly)

    write_tsv(
        Path("data/manifest.tsv"),
        "dataset_id\turl\tversion_or_build\tchecksum\tnote",
        [
            f"NOAA_GHCN_Daily\t{NOAA_DAILY_URL}\t{start_date}:{end_date}\t{sha256_file(noaa_path)}\tDaily-summaries {start_year}–{end_year} (TMAX/TMIN, 6 stations)",
            f"CDC_WONDER_X30\thttps://wonder.cdc.gov/\t{wonder_source}\t{sha256_file(outcome_weekly_path)}\tICD-10 X30 weekly outcome (age 65+; aggregated)",
        ],
    )

    write_tsv(
        Path("results/dataset_retrieval_log.tsv"),
        "dataset_id\tretrieval_datetime_utc\tsource_url\tversion_or_revision_tag\tchecksum\tn_records",
        retrieval_rows
        + [
            f"CDC_WONDER_X30\t{now}\thttps://wonder.cdc.gov/\t{wonder_source}\t{sha256_file(outcome_weekly_path)}\t{n_outcome}",
        ],
    )

    (raw_dir / "fetch_metadata.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now,
                "noaa_start_date": start_date,
                "noaa_end_date": end_date,
                "station_count": len(STATIONS),
                "noaa_rows": int(len(noaa_raw)),
                "cdc_wonder_source": wonder_source,
                "cdc_wonder_rows": int(n_outcome),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Fetch stage complete — NOAA rows: {len(noaa_raw)}, CDC WONDER rows: {n_outcome} (source: {wonder_source})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
