#!/usr/bin/env python3
"""Verify 2021 AFOS archives and retry only missing date/filter batches."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from zipfile import BadZipFile

import pandas as pd
import requests

from .fetch_ajpm_nws import FILTERS, archive_name, batches, cached_batches, fetch
from .stage_ajpm_outreach_2021 import ARCHIVE, OUTPUT, write_table

START, STOP = date(2021, 4, 18), date(2021, 10, 3)


def acquire(original, start, stop, kind, *, download):
    try:
        row = fetch(original, start, stop, kind, 25, allow_download=download)
    except (requests.RequestException, ValueError, OSError, BadZipFile) as error:
        if download and stop - start > timedelta(days=1):
            middle = start + (stop - start) // 2
            return (acquire(original, start, middle, kind, download=True)
                    + acquire(original, middle, stop, kind, download=True))
        print(f"{start} {stop} {kind}: {error}", flush=True)
        return []
    print(f"{start} {stop} {kind}: {row['status']}, {row['products']} products", flush=True)
    return [row]


def missing_windows(original, start, stop, kind):
    if (original / archive_name(start, stop, kind)).is_file():
        return
    if not list(cached_batches(original, start, stop, kind)):
        yield start, stop, kind
        return
    middle = start + (stop - start) // 2
    yield from missing_windows(original, start, middle, kind)
    yield from missing_windows(original, middle, stop, kind)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    original = ARCHIVE / "nws_original"
    original.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    windows = list(batches(START, STOP, 7))
    if not args.inventory:
        missing = [piece for window in windows for piece in missing_windows(original, *window)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(lambda key: acquire(original, *key, download=True), missing):
                pass
    rows = [row for window in windows for key in cached_batches(original, *window)
            for row in acquire(original, *key, download=False)]
    if rows:
        write_table(OUTPUT, "nws_original_coverage.tsv", pd.DataFrame(rows))
    covered = {(row["filter"], start + timedelta(days=day))
               for row in rows for start in [row["start_utc"]]
               for day in range((row["stop_exclusive_utc"] - start).days)}
    daily = pd.DataFrame.from_records([
        (day, content, (content, day) in covered) for content in FILTERS.values()
        for day in pd.date_range(START, STOP - timedelta(days=1)).date
    ], columns=["date_utc", "filter", "archive_verified"])
    write_table(OUTPUT, "nws_original_daily_coverage.tsv", daily)
    print(f"Verified {daily.archive_verified.sum()}/{len(daily)} original-product filter-days.", flush=True)
    return int(not daily.archive_verified.all())


if __name__ == "__main__":
    raise SystemExit(main())
