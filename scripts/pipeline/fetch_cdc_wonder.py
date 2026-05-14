#!/usr/bin/env python3
from __future__ import annotations

import calendar
import csv
import hashlib
import re
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

WONDER_D76 = "https://wonder.cdc.gov/controller/datarequest/D76"
WONDER_D176 = "https://wonder.cdc.gov/controller/datarequest/D176"

AGE_GROUPS_65PLUS = ["65-69", "70-74", "75-79", "80-84", "85+"]
AGE_LABEL_MAP = {
    "65-69": "65-74",
    "70-74": "65-74",
    "75-79": "75-84",
    "80-84": "75-84",
    "85+": "85plus",
}

YEAR_RANGE_FINALIZED = list(range(1999, 2023))
YEAR_RANGE_PROVISIONAL = list(range(2023, 2025))

SUPPRESSED_IMPUTE = 5
POP_65PLUS_M = {y: 34.0 + (y - 1999) * (58.0 - 34.0) / 25.0 for y in range(1999, 2026)}


def _wonder_params_d76(years: list[int]) -> dict:
    return {
        "accept_datause_restrictions": "true",
        "action-Send": "Send",
        "B_1": "D76.V2-level1",
        "B_2": "D76.V25-level1",
        "B_3": "D76.V7-level1",
        "F_D76.V2": "F",
        "V_D76.V2": [str(y) for y in years],
        "F_D76.V5": "F",
        "V_D76.V5": "X30",
        "F_D76.V7": "F",
        "V_D76.V7": AGE_GROUPS_65PLUS,
        "M_D76.V1": "D76.M1",
        "O_timeout": "600",
        "O_show_suppressed": "true",
    }


def _wonder_params_d176(years: list[int]) -> dict:
    return {
        "accept_datause_restrictions": "true",
        "action-Send": "Send",
        "B_1": "D176.V1-level1",
        "B_2": "D176.V3-level1",
        "B_3": "D176.V8-level1",
        "F_D176.V1": "F",
        "V_D176.V1": [str(y) for y in years],
        "F_D176.V4": "F",
        "V_D176.V4": "X30",
        "F_D176.V8": "F",
        "V_D176.V8": AGE_GROUPS_65PLUS,
        "M_D176.V1": "D176.M1",
        "O_timeout": "600",
        "O_show_suppressed": "true",
    }


def _parse_wonder_html(html: str) -> pd.DataFrame | None:
    """Extract tab-delimited data from WONDER HTML response <pre> block."""
    match = re.search(r"<pre[^>]*>(.*?)</pre>", html, re.DOTALL | re.IGNORECASE)
    if not match:
        return None
    raw = match.group(1).strip()
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith('"Notes"')]
    if len(lines) < 2:
        return None
    try:
        df = pd.read_csv(StringIO("\n".join(lines)), sep="\t", dtype=str)
        return df
    except Exception:
        return None


def _fetch_wonder_endpoint(url: str, params: dict, timeout: int = 60) -> pd.DataFrame | None:
    try:
        resp = requests.post(url, data=params, timeout=timeout)
        if resp.status_code != 200:
            return None
        return _parse_wonder_html(resp.text)
    except Exception:
        return None


def parse_wonder_x30_tsv(
    path: Path,
    year_min: int | None = None,
    year_max: int | None = None,
) -> pd.DataFrame:
    monthly: dict[tuple[int, int], dict] = {}
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("Notes", "").strip():
                break
            month_code = row.get("Month Code", "").strip()
            if not month_code or "/" not in month_code:
                continue
            year = int(month_code.split("/")[0])
            if year_min is not None and year < year_min:
                continue
            if year_max is not None and year > year_max:
                continue
            deaths_str = row.get("Deaths", "").strip()
            if deaths_str == "Suppressed":
                deaths, suppressed = SUPPRESSED_IMPUTE, True
            elif deaths_str.isdigit():
                deaths, suppressed = int(deaths_str), False
            else:
                continue
            month = int(month_code.split("/")[1])
            key = (year, month)
            if key not in monthly:
                monthly[key] = {"deaths": 0, "suppressed": False}
            monthly[key]["deaths"] += deaths
            monthly[key]["suppressed"] = monthly[key]["suppressed"] or suppressed

    if not monthly:
        return pd.DataFrame()

    weekly_acc: dict[tuple[int, int], dict] = {}
    for (year, month), agg in monthly.items():
        month_start = pd.Timestamp(year, month, 1)
        month_end = pd.Timestamp(year, month, calendar.monthrange(year, month)[1])
        week_days: dict[tuple[int, int], int] = {}
        current = month_start
        while current <= month_end:
            iso = current.isocalendar()
            k = (int(iso[0]), int(iso[1]))
            week_days[k] = week_days.get(k, 0) + 1
            current += pd.Timedelta(days=1)
        total_days = sum(week_days.values())
        pop = POP_65PLUS_M.get(year, 46.0)
        for (iso_year, iso_week), days in week_days.items():
            frac = days / total_days
            w_deaths = agg["deaths"] * frac
            rate = (w_deaths / (pop * 1e6)) * 1e5
            wk = (iso_year, iso_week)
            if wk not in weekly_acc:
                weekly_acc[wk] = {"deaths": 0.0, "rate": 0.0, "suppressed": False, "pop": pop}
            weekly_acc[wk]["deaths"] += w_deaths
            weekly_acc[wk]["rate"] += rate
            weekly_acc[wk]["suppressed"] = weekly_acc[wk]["suppressed"] or agg["suppressed"]

    rows = [
        {
            "mmwr_year": iso_year,
            "mmwr_week": iso_week,
            "age_group": "65plus",
            "deaths": round(v["deaths"], 2),
            "pop_100k": round(v["pop"] * 1000, 1),
            "outcome_rate_per_100000": round(v["rate"], 4),
            "outcome_source": "CDC_WONDER_X30",
            "suppressed": v["suppressed"],
        }
        for (iso_year, iso_week), v in weekly_acc.items()
    ]
    return pd.DataFrame(rows).sort_values(["mmwr_year", "mmwr_week"]).reset_index(drop=True)


def fetch_x30_weekly(raw_dir: Path) -> tuple[pd.DataFrame, str]:
    x30_path = raw_dir / "wonder_x30_1999_2020.tsv"
    x30_d158_path = raw_dir / "wonder_x30_2021_2024.tsv"
    if x30_path.exists():
        df_1999_2020 = parse_wonder_x30_tsv(x30_path)
        if len(df_1999_2020) > 10:
            if x30_d158_path.exists():
                df_2021_2024 = parse_wonder_x30_tsv(x30_d158_path, year_min=2021, year_max=2024)
                if len(df_2021_2024) > 0:
                    df = pd.concat([df_1999_2020, df_2021_2024], ignore_index=True)
                    df = df.sort_values(["mmwr_year", "mmwr_week"]).reset_index(drop=True)
                else:
                    df = df_1999_2020
            else:
                df = df_1999_2020
            raw_path = raw_dir / "wonder_x30_parsed.csv"
            df.to_csv(raw_path, index=False)
            return df, "CDC_WONDER_X30"

    def _normalize_wonder_weekly(df_raw: pd.DataFrame, label: str) -> pd.DataFrame:
        df = df_raw.copy()
        df.columns = [c.strip() for c in df.columns]
        df = df.rename(
            columns={
                "Year": "mmwr_year",
                "MMWR Week": "mmwr_week",
                "Age Group": "age_group_detail",
                "Deaths": "deaths",
                "Population": "pop_100k",
                "Crude Rate": "outcome_rate_per_100000",
            }
        )
        df["mmwr_year"] = pd.to_numeric(df.get("mmwr_year", pd.Series(dtype=float)), errors="coerce")
        df["mmwr_week"] = pd.to_numeric(df.get("mmwr_week", pd.Series(dtype=float)), errors="coerce")
        df = df.dropna(subset=["mmwr_year", "mmwr_week"]).copy()
        df["age_group"] = (
            df.get("age_group_detail", pd.Series(["65plus"] * len(df)))
            .map(AGE_LABEL_MAP)
            .fillna("65plus")
        )
        df["outcome_source"] = label
        df["suppressed"] = False
        df["outcome_rate_per_100000"] = pd.to_numeric(
            df.get("outcome_rate_per_100000", pd.Series(dtype=float)), errors="coerce"
        ).fillna(0.0)
        return df

    # NOTE: CDC WONDER often blocks programmatic scraping from headless clients.
    # For reviewer-facing reproducibility, the supported path is to provide
    # exported TSVs under data/raw/ and parse them deterministically.
    #
    # If you have a stable WONDER API workflow in your environment, you may opt
    # into the experimental auto-fetch by setting:
    #   WONDER_AUTOFETCH=1
    import os

    if os.environ.get("WONDER_AUTOFETCH", "").strip() not in {"1", "true", "TRUE", "yes", "YES"}:
        raise RuntimeError(
            "CDC WONDER input TSVs not found under data/raw/. "
            "Please export and save:\n"
            "  - data/raw/wonder_x30_1999_2020.tsv\n"
            "  - data/raw/wonder_x30_2021_2024.tsv\n"
            "Then re-run the fetch stage.\n"
            "If you understand CDC WONDER access constraints and want to try the experimental "
            "programmatic path, set WONDER_AUTOFETCH=1."
        )

    parts: list[pd.DataFrame] = []
    used_labels: list[str] = []
    for years, url, params_fn, label in [
        (YEAR_RANGE_FINALIZED, WONDER_D76, _wonder_params_d76, "WONDER_D76"),
        (YEAR_RANGE_PROVISIONAL, WONDER_D176, _wonder_params_d176, "WONDER_D176"),
    ]:
        if not years:
            continue
        df_raw = _fetch_wonder_endpoint(url, params_fn(years), timeout=90)
        if df_raw is None or len(df_raw) <= 5:
            continue
        df_norm = _normalize_wonder_weekly(df_raw, label=label)
        if not df_norm.empty:
            parts.append(df_norm)
            used_labels.append(label)

    if not parts:
        raise RuntimeError(
            "CDC WONDER programmatic fetch failed. "
            "Please use manual exports (TSV) and place them under data/raw/."
        )

    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["mmwr_year", "mmwr_week"]).reset_index(drop=True)
    raw_path = raw_dir / "wonder_x30_raw.csv"
    out.to_csv(raw_path, index=False)
    source_label = "+".join(used_labels) if used_labels else "CDC_WONDER"
    return out, source_label


def fetch_t67x_weekly(raw_dir: Path) -> tuple[pd.DataFrame, str]:
    # Backward-compatible alias (historical name; now fetches X30).
    return fetch_x30_weekly(raw_dir)


if __name__ == "__main__":
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    df, src = fetch_x30_weekly(raw)
    print(f"Source: {src}  Rows: {len(df)}")
    print(df.head())
