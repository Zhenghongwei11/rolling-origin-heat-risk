"""Validate native CDC WONDER weekly mortality exports for weekly heat mortality analyses."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path

import pandas as pd

WONDER_URL = "https://wonder.cdc.gov/mcd-icd10-provisional.html"
HEAT_SEASON = range(18, 40)
EXPORT_NAME = "wonder_x30_65plus_mmwr_week.tsv"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mmwr_start(year: int, week: int) -> pd.Timestamp:
    january_fourth = pd.Timestamp(year=year, month=1, day=4)
    first_sunday = january_fourth - pd.Timedelta(days=(january_fourth.dayofweek + 1) % 7)
    return first_sunday + pd.Timedelta(weeks=week - 1)


def parse_week(row: dict[str, str]) -> tuple[int, int] | None:
    value = (row.get("MMWR Week Code") or row["MMWR Week"]).strip()
    if re.fullmatch(r"\d{4}/99", value):
        return None
    if re.fullmatch(r"(?:week )?not available|unknown|99", value, re.I):
        return None
    year_value = row.get("MMWR Year Code") or row.get("MMWR Year") or ""
    combined = re.fullmatch(r"(\d{4})\s*(?:[-/ ](?:W(?:eek)?\s*)?)\s*(\d{1,2})", value, re.I)
    if combined:
        year, week = map(int, combined.groups())
        if year_value and not re.match(rf"^{year}\b", year_value.strip()):
            raise ValueError(f"MMWR year disagrees with week code: {year_value}, {value}")
    elif re.fullmatch(r"\d{1,2}", value) and re.match(r"^\d{4}\b", year_value):
        year, week = int(year_value[:4]), int(value)
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        end = pd.Timestamp(value)
        if end.dayofweek != 5:
            raise ValueError(f"MMWR week ending date must be a Saturday: {value}")
        year = (end - pd.Timedelta(days=3)).year
        week = (end - mmwr_start(year, 1)).days // 7 + 1
    else:
        raise ValueError(f"Cannot read MMWR week: {value!r}")
    if not 2018 <= year <= 2099 or week < 1 or mmwr_start(year, week) >= mmwr_start(year + 1, 1):
        raise ValueError(f"Invalid MMWR year or week: {year}/{week}")
    return year, week


def read_wonder_weekly(path: Path, start_year: int, end_year: int) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Native CDC WONDER export missing: {path}. See the data sources in the repository README.")
    raw = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(raw), delimiter="\t")
    required = {"MMWR Week", "Deaths"}
    allowed = required | {"Notes", "MMWR Week Code", "MMWR Year", "MMWR Year Code", "Population",
                          "Crude Rate", "Crude Rate Lower 95% Confidence Interval",
                          "Crude Rate Upper 95% Confidence Interval", "Crude Rate Standard Error"}
    fields = set(reader.fieldnames or ())
    if not required.issubset(fields) or fields - allowed:
        raise ValueError("Use the native MMWR Week export with a single national count per week.")
    filters = {}
    for line in raw.splitlines():
        key, sep, value = line.strip('"').partition(":")
        if sep:
            filters[key.strip().casefold()] = value.strip()
    grouping = {part.strip().casefold() for part in filters.get("group by", "").split(";")}
    if grouping not in ({"mmwr week"}, {"mmwr year", "mmwr week"}):
        raise ValueError("The export footer must specify MMWR Week grouping.")
    cause = next((filters[key] for key in ("ucd - icd-10 codes", "icd-10 codes",
                                           "underlying cause of death") if key in filters), "")
    if not re.fullmatch(r"X30(?:\s*\([^()]*\))?", cause, re.I):
        raise ValueError("The export footer must document X30 as the only underlying cause.")
    ages = re.sub(r"\s+years?\b", "", filters.get("ten-year age groups", ""), flags=re.I)
    if set(re.split(r"\s*;\s*", ages.replace("–", "-"))) != {"65-74", "75-84", "85+"}:
        raise ValueError("The export footer must document age selections 65–74, 75–84, and 85+.")
    for key, value in filters.items():
        if re.search(r"\b(state|county|division|region|urbanization|gender|sex|race|hispanic)\b", key):
            if value.casefold() not in {"*all*", "all", "all values", "united states"}:
                raise ValueError(f"The national 65+ benchmark cannot use a restricted {key} filter.")

    records = {}
    for row in reader:
        if not row["MMWR Week"]:
            continue
        week = parse_week(row)
        if week is None:
            continue
        if week in records:
            raise ValueError(f"Duplicate MMWR year/week in the source: {week}")
        count = row["Deaths"].strip()
        if count.casefold() in {"suppressed", "not available", "not applicable", ""}:
            records[week] = (pd.NA, "suppressed" if count.casefold() == "suppressed" else "missing")
        elif re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)", count):
            records[week] = (int(count.replace(",", "")), "observed")
        else:
            raise ValueError(f"Noninteger or unrecognized death count at {week}: {count!r}")
    if not records or not any(start_year <= year <= end_year and week in HEAT_SEASON
                              for year, week in records):
        raise ValueError("No native MMWR heat-season weeks were found in the study period.")
    result = pd.DataFrame(
        [(year, week, mmwr_start(year, week), *records.get((year, week), (pd.NA, "missing")))
         for year in range(start_year, end_year + 1) for week in HEAT_SEASON],
        columns=["mmwr_year", "mmwr_week", "target_week", "deaths", "status"],
    )
    result["deaths"] = result["deaths"].astype("Int64")
    return result
