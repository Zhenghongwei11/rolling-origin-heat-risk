#!/usr/bin/env python3
"""Recover dated 2022 South and West heat-warning polygons from IEM."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date, datetime, timedelta
from itertools import groupby
from pathlib import Path
import re
from struct import unpack_from
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from zipfile import BadZipFile, ZipFile

import requests

from .stage_ajpm_regional import DATA, RESULTS, sha256

STATES = {
    "south": set("AL AR DC DE FL GA KY LA MD MS NC OK SC TN TX VA WV".split()),
    "west": set("AZ CA CO ID MT NM NV OR UT WA WY".split()),
}
STATES["south_west"] = STATES["south"] | STATES["west"]
CODES = {("HT", "Y"), ("EH", "W"), ("EH", "A")}
ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py"
FOLDER = DATA / "as_issued" / "nws_geometry"
INVENTORY = RESULTS / "as_issued" / "nws_2022_geometry_coverage.tsv"
START, STOP = date(2022, 4, 17), date(2022, 10, 2)
NAME = re.compile(r"iem_(south_west|south|west)_heat_(\d{8})_(\d{8})\.zip")


def source_url(start: date, stop: date, group: str = "south_west") -> str:
    return ENDPOINT + "?" + urlencode({
        "accept": "shapefile", "sts": f"{start}T00:00Z", "ets": f"{stop}T00:00Z",
        "location_group": "states", "states": ",".join(sorted(STATES[group])), "limitps": 1,
        "phenomena": "HT,EH,EH", "significance": "Y,W,A", "simple": 0,
    })


def verify(path: Path, group: str = "south_west") -> int:
    with ZipFile(path) as archive:
        members = {Path(name).suffix: name for name in archive.namelist()}
        if len(members) != len(archive.namelist()) or not {".csv", ".shp", ".shx", ".dbf", ".prj"} <= members.keys():
            raise ValueError(f"Incomplete shapefile archive: {path.name}")
        invalid = archive.testzip()
        if invalid is not None:
            raise ValueError(f"ZIP integrity failure at {invalid}: {path.name}")
        lines = archive.read(members[".csv"]).decode("utf-8-sig").splitlines()
        data = list(csv.DictReader(lines))
        if not lines or not {"GTYPE", "NWS_UGC", "PHENOM", "SIG"} <= set(lines[0].split(",")):
            raise ValueError(f"Missing historical warning fields: {path.name}")
        if any(row["GTYPE"] != "C" or row["NWS_UGC"][:2] not in STATES[group]
               or (row["PHENOM"], row["SIG"]) not in CODES for row in data):
            raise ValueError(f"Unexpected warning type or area: {path.name}")
        shp, shx, dbf = (archive.read(members[ext]) for ext in (".shp", ".shx", ".dbf"))
        if (len(shp) < 100 or len(shx) != 100 + 8 * len(data) or len(dbf) < 32
                or unpack_from(">i", shp, 0)[0] != 9994 or unpack_from("<2i", shp, 28) != (1000, 5)
                or unpack_from(">i", shp, 24)[0] * 2 != len(shp)
                or unpack_from("<I", dbf, 4)[0] != len(data)):
            raise ValueError(f"Polygon, index and attribute record counts disagree: {path.name}")
    return len(data)


def days(start: date, stop: date) -> set[date]:
    return {start + timedelta(days=i) for i in range((stop - start).days)}


def inventory(folder: Path, manifest: Path, group: str) -> set[date]:
    rows = []
    covered = {region: set() for region in STATES}
    for path in sorted(folder.glob("iem_*_heat_2022*.zip")):
        match = NAME.fullmatch(path.name)
        if match is None:
            continue
        region, first, last = match.groups()
        start, stop = (datetime.strptime(s, "%Y%m%d").date() for s in (first, last))
        if not START <= start < stop <= STOP:
            raise ValueError(f"Geometry batch lies outside the study window: {path.name}")
        count = verify(path, region)
        covered[region].update(days(start, stop))
        rows.append({"start_utc": start, "stop_exclusive_utc": stop, "file": path.name,
                     "region_filter": region, "polygon_rows": count, "sha256": sha256(path),
                     "url": source_url(start, stop, region)})
    if rows:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=manifest.parent, delete=False) as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        Path(out.name).replace(manifest)
    both = covered["south_west"] | (covered["south"] & covered["west"])
    print(f"Verified {len(rows)} archives covering {len(both)}/{(STOP-START).days} query dates.", flush=True)
    return both if group == "south_west" else covered["south_west"] | covered[group]


def missing_batches(start: date, stop: date, covered: set[date], width: int):
    missing = sorted(days(start, stop) - covered)
    for _, dates in groupby(enumerate(missing), key=lambda item: item[1].toordinal() - item[0]):
        contiguous = [day for _, day in dates]
        for i in range(0, len(contiguous), width):
            yield contiguous[i], contiguous[min(i + width, len(contiguous)) - 1] + timedelta(days=1)


def fetch(folder: Path, start: date, stop: date, group: str) -> int:
    path = folder / f"iem_{group}_heat_{start:%Y%m%d}_{stop:%Y%m%d}.zip"
    if path.exists():
        return verify(path, group)
    with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        with requests.get(source_url(start, stop, group), timeout=(15, 50), stream=True) as response:
            response.raise_for_status()
            with staged.open("wb") as handle:
                for chunk in response.iter_content(128 * 1024):
                    handle.write(chunk)
        count = verify(staged, group)
        staged.replace(path)
        return count
    finally:
        staged.unlink(missing_ok=True)


def recover(folder: Path, start: date, stop: date, group: str):
    try:
        count = fetch(folder, start, stop, group)
    except (requests.RequestException, BadZipFile, ValueError) as error:
        middle = start + (stop - start) // 2
        print(f"{start} to {stop} {group} failed: {error}", flush=True)
        if middle != start:
            recover(folder, start, middle, group)
            recover(folder, middle, stop, group)
        elif group == "south_west":
            recover(folder, start, stop, "south")
            recover(folder, start, stop, "west")
    else:
        print(f"{start} to {stop} {group}: {count} polygon rows verified", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=START)
    parser.add_argument("--stop", type=date.fromisoformat, default=STOP)
    parser.add_argument("--days", type=int, choices=range(1, 8), default=2)
    parser.add_argument("--group", choices=STATES, default="south_west")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--output", type=Path, default=FOLDER)
    parser.add_argument("--manifest", type=Path, default=INVENTORY)
    parser.add_argument("--inventory", action="store_true")
    options = parser.parse_args()
    if not START <= options.start < options.stop <= STOP:
        parser.error("The requested dates must lie inside the April 17 to October 2, 2022 query window.")
    options.output.mkdir(parents=True, exist_ok=True)
    covered = inventory(options.output, options.manifest, options.group)
    if not options.inventory:
        missing = list(missing_batches(options.start, options.stop, covered, options.days))
        with ThreadPoolExecutor(max_workers=options.workers) as pool:
            futures = [pool.submit(recover, options.output, start, stop, options.group) for start, stop in missing]
            for future in as_completed(futures):
                future.result()
        covered = inventory(options.output, options.manifest, options.group)
    return int(bool(days(options.start, options.stop) - covered))


if __name__ == "__main__":
    raise SystemExit(main())
