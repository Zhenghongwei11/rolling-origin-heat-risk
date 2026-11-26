#!/usr/bin/env python3
"""Retrieve the monthly NOAA state Tmax snapshots required by the regional pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from .stage_ajpm_regional import DATA

NOAA = "https://www.ncei.noaa.gov/data/nclimgrid-daily/access/averages"
NOAA_MIRROR = "https://noaa-nclimgrid-daily-pds.s3.amazonaws.com/access/averages"
MONTHS = tuple((year, month) for year in range(2018, 2026) for month in range(4, 10))


def download_month(item: tuple[int, int]) -> Path:
    year, month = item
    filename = f"tmax-{year}{month:02d}-ste-scaled.csv"
    path = DATA / "noaa" / filename
    if path.is_file() and path.stat().st_size > 1000:
        return path
    response = requests.get(f"{NOAA}/{year}/{filename}", timeout=30)
    response.raise_for_status()
    if not response.content.startswith(b"ste,") or not response.headers.get("Content-Type", "").startswith("text/csv"):
        raise ValueError(f"Expected a NOAA state-average CSV: {response.url}")
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(response.content)
    Path(temporary.name).replace(path)
    return path


def download_dc(item: tuple[int, int]) -> Path:
    year, month = item
    filename = f"tmax-{year}{month:02d}-cty-scaled.csv"
    path = DATA / "noaa" / f"dc-{year}{month:02d}.csv"
    if path.is_file() and path.stat().st_size > 100:
        return path
    url = f"{NOAA_MIRROR}/{year}/{filename}"
    try:
        response = requests.get(url, timeout=18)
        response.raise_for_status()
    except requests.RequestException:
        response = requests.get(f"{NOAA}/{year}/{filename}", timeout=35)
        response.raise_for_status()
    rows = [row for row in csv.reader(StringIO(response.text))
            if len(row) >= 6 and row[2] == "DC: District of Columbia"]
    if len(rows) != 1:
        raise ValueError(f"Expected a single DC area average in {response.url}")
    values = rows[0]
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False) as tmp:
        writer = csv.writer(tmp)
        writer.writerow([response.url, hashlib.sha256(response.content).hexdigest()])
        writer.writerow(values)
    Path(tmp.name).replace(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-target-week", action="store_true",
                        help="Include October 2021 and 2022 for target-week Tmax through week 39.")
    options = parser.parse_args()
    months = MONTHS + ((2021, 10), (2022, 10)) if options.include_target_week else MONTHS
    (DATA / "noaa").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(download_month, months))
        districts = list(pool.map(download_dc, months))
    print(f"{len(sources)} nClimGrid monthly state Tmax files available.")
    print(f"{len(districts)} matching monthly DC area averages available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
