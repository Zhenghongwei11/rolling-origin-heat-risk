#!/usr/bin/env python3
"""Retrieve auditable 2020 Census DHC P12 age counts by tabulation block."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

import requests

from .stage_ajpm_regional import DATA, STATE_REGION, sha256

ENDPOINT = "https://api.census.gov/data/2020/dec/dhc"
STATES = tuple(fips for fips, region in STATE_REGION.items() if region in ("South", "West"))
AGE_FIELDS = tuple(f"P12_{number:03d}N" for number in (*range(20, 26), *range(44, 50)))
TOTAL = "P12_001N"
FIELDS = (TOTAL, *AGE_FIELDS)
GEOGRAPHY = {"state": 2, "county": 3, "tract": 6, "block": 4}
DEFAULT_OUT = DATA / "as_issued" / "census_2020_p12"


def query(session: requests.Session, key: str, params: list[tuple[str, str]]) -> list[list[str]]:
    try:
        response = session.get(ENDPOINT, params=[*params, ("key", key)], timeout=(15, 180))
    except requests.RequestException:
        raise ValueError("Census API request failed before returning a response.") from None
    if not response.ok:
        raise ValueError(f"Census API returned HTTP {response.status_code}.")
    try:
        payload = response.json()
    except ValueError:
        raise ValueError("Census API returned a non-JSON response. Check key activation.") from None
    if not isinstance(payload, list) or len(payload) < 2 or not all(isinstance(row, list) for row in payload):
        raise ValueError("Census API returned no data rows.")
    return payload


def parse_rows(payload: list[list[str]], levels: tuple[str, ...], scope: str):
    header, *rows = payload
    columns = (*FIELDS, *levels)
    if len(header) != len(columns) or set(header) != set(columns):
        raise ValueError(f"Unexpected P12 fields for geography {scope}.")
    indexes = [header.index(field) for field in columns]
    seen = set()
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"Truncated P12 row for geography {scope}.")
        values = [row[i] for i in indexes]
        counts, geo = values[:len(FIELDS)], values[len(FIELDS):]
        if any(not isinstance(value, str) or re.fullmatch(r"[0-9]+", value) is None for value in counts):
            raise ValueError(f"Missing or invalid P12 population count for geography {scope}.")
        if any(not isinstance(part, str) or len(part) != GEOGRAPHY[level] or re.fullmatch(r"[0-9]+", part) is None
               for level, part in zip(levels, geo)):
            raise ValueError(f"Invalid Census geography code in {scope}.")
        geoid = "".join(geo)
        if not geoid.startswith(scope) or geoid in seen:
            raise ValueError(f"Unexpected or duplicate Census GEOID {geoid} in {scope}.")
        seen.add(geoid)
        people = tuple(map(int, counts))
        older = sum(people[1:])
        if older > people[0]:
            raise ValueError(f"Age counts exceed total population in {geoid}.")
        yield geoid, older, *people


def fetch_scope(session: requests.Session, key: str, state: str, county: str | None, out: Path) -> dict:
    scope = state + (county or "")
    common = [("get", ",".join(FIELDS))]
    block_params = [*common, ("for", "block:*"), ("in", f"state:{state}"),
                    ("in", f"county:{county or '*'}"), ("in", "tract:*")]
    aggregate_params = [*common, ("for", f"county:{county}"), ("in", f"state:{state}")] if county else [
        *common, ("for", f"state:{state}")]
    aggregate_levels = ("state", "county") if county else ("state",)
    aggregate, = parse_rows(query(session, key, aggregate_params), aggregate_levels, scope)
    rows = parse_rows(query(session, key, block_params), tuple(GEOGRAPHY), scope)
    target = out / f"p12_blocks_{scope}.tsv.gz"
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / target.name
        block_count = total = age65plus = 0
        with gzip.GzipFile(staged, "w", mtime=0) as archive, io.TextIOWrapper(archive, encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(("geoid", "population_age65plus", *FIELDS))
            for record in rows:
                writer.writerow(record)
                block_count += 1
                age65plus += record[1]
                total += record[2]
        staged.replace(target)
    return {"scope_fips": scope, "file": target.name, "sha256": sha256(target), "blocks": block_count,
            "block_total_population": total, "published_total_population": aggregate[2],
            "block_age65plus": age65plus, "published_age65plus": aggregate[1],
            "blocks_url": f"{ENDPOINT}?{urlencode(block_params)}",
            "aggregate_url": f"{ENDPOINT}?{urlencode(aggregate_params)}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", choices=STATES, help="Run one study state first. Default is all study states and DC.")
    parser.add_argument("--county", help="Optional three-digit county FIPS for a single-state probe.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.county and (not args.state or not re.fullmatch(r"[0-9]{3}", args.county)):
        parser.error("--county requires --state and a three-digit county FIPS code.")
    key = os.environ.get("CENSUS_API_KEY", "").strip()
    if not key:
        parser.exit(2, "CENSUS_API_KEY is required. Request and activate a free key at https://api.census.gov/data/key_signup.html\n")
    args.output.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for state in (args.state,) if args.state else STATES:
            try:
                record = fetch_scope(session, key, state, args.county, args.output)
            except ValueError as error:
                parser.exit(1, f"P12 fetch failed for state {state}: {error}\n")
            manifest = args.output / f"p12_manifest_{record['scope_fips']}.tsv"
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(record), delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerow(record)
            print(f"{record['scope_fips']}: {record['blocks']:,} P12 block rows validated.", flush=True)


if __name__ == "__main__":
    main()
