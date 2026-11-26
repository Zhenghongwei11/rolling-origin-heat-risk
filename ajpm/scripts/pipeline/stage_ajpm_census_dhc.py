#!/usr/bin/env python3
"""Stage block P12 counts from archived official 2020 Census DHC summary files."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import BadZipFile, ZipFile

import requests

from .fetch_ajpm_census_p12 import DEFAULT_OUT, FIELDS, STATES
from .stage_ajpm_census_blocks import read_block_geoids
from .stage_ajpm_regional import DATA, RESULTS, sha256

GEOID = re.compile(r"[0-9]{15}")
ARCHIVES = RESULTS / "as_issued" / "census_2020_dhc_archive_availability.tsv"
POINTS = RESULTS / "as_issued" / "census_2020_block_internal_points.parquet"
STUDY_GEOGRAPHY = DATA / "as_issued" / "census_2020_states_esri.geojson"
COLUMNS = tuple(int(field[4:7]) - 1 for field in FIELDS)
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def fetch_ranges(url: str, path: Path, members: tuple[str, ...]) -> bool:
    """Fetch the ZIP directory and complete ranges containing the two required members."""
    with requests.Session() as session:
        def fetch(start: int | None, end: int) -> tuple[int, int, bytes] | None:
            requested = f"-{end}" if start is None else f"{start}-{end}"
            for attempt in range(3):
                try:
                    with session.get(url, headers={"Range": "bytes=" + requested, "Connection": "close"},
                                     stream=True, timeout=(12, 60)) as response:
                        response.raise_for_status()
                        if response.status_code == 200:
                            return None
                        info = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                        if response.status_code != 206 or info is None:
                            raise ValueError("The archive returned an invalid HTTP range.")
                        first, last, size = map(int, info.groups())
                        expected = (max(size - end, 0), size - 1) if start is None else (start, end)
                        data = response.content
                        if (first, last) != expected or len(data) != last - first + 1:
                            raise ValueError("The archive range bytes do not match the request.")
                        return first, size, data
                except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                    if attempt == 2:
                        raise
                    sleep(attempt + 1)

        tail = fetch(None, 65536)
        if tail is None:
            return False
        start, size, payload = tail
        with path.open("wb") as handle:
            handle.seek(start)
            handle.write(payload)
        with ZipFile(path) as directory:
            offsets = sorted([info.header_offset for info in directory.infolist()] + [start, size])
            bounds = [(directory.getinfo(name).header_offset, directory.getinfo(name).compress_size)
                      for name in members]
        with path.open("r+b") as handle:
            for first, compressed in bounds:
                if first >= start:
                    continue
                # Include the local header and, when it intersects, the already-cached tail.
                subsequent = min(offset for offset in offsets if offset > first and offset != start)
                stop = min(subsequent, start)
                if stop - first < 30 or subsequent - first < compressed + 30:
                    raise ValueError("Invalid ZIP member extent in the archive directory.")
                part = fetch(first, stop - 1)
                if part is None or part[1] != size:
                    raise ValueError("The archive discarded or changed the requested ZIP ranges.")
                handle.seek(first)
                handle.write(part[2])
        return True


def read_records(archive: ZipFile, state: str, fips: str, expected: set[str]):
    block_records = {}
    aggregate = None
    with archive.open(f"{state}geo2020.dhc") as source:
        for line in source:
            fields = line.rstrip(b"\r\n").split(b"|")
            if len(fields) != 97:
                raise ValueError(f"Unexpected DHC geography layout in {state}.")
            # Only the identifier columns are needed. Some archive place names use legacy encodings.
            row = [part.decode("ascii") for part in fields[:10]]
            if row[:2] != ["DHCST", state.upper()]:
                raise ValueError(f"DHC geographic file header disagrees with state {state}.")
            if row[8] == "0400000US" + fips:
                aggregate = row[7]
            if row[2:5] != ["100", "00", "00"]:
                continue
            block = row[9]
            if not GEOID.fullmatch(block) or row[8] != "1000000US" + block or not block.startswith(fips):
                raise ValueError(f"Unexpected DHC block GEOID in {state}.")
            if row[7] in block_records:
                raise ValueError(f"Duplicate logical record number in {state}.")
            block_records[row[7]] = block
    blocks = set(block_records.values())
    if not aggregate or blocks != expected or len(blocks) != len(block_records):
        raise ValueError(f"DHC block GEOIDs differ from the verified crosswalk in {state}. "
                         f"Missing: {len(expected - blocks)}. Extra: {len(blocks - expected)}.")
    block_records[aggregate] = fips
    with archive.open(f"{state}000062020.dhc") as source:
        for line in source:
            row = line.rstrip(b"\r\n").split(b"|")
            if len(row) != 247 or row[:4] != [b"DHCST", state.upper().encode(), b"000", b"06"]:
                raise ValueError(f"Unexpected DHC segment 6 layout in {state}.")
            number = row[4].decode("ascii")
            if number not in block_records:
                continue
            geoid = block_records.pop(number)
            cells = tuple(map(int, row[149:198]))
            if (min(cells) < 0 or cells[0] != cells[1] + cells[25]
                    or cells[1] != sum(cells[2:25]) or cells[25] != sum(cells[26:49])):
                raise ValueError(f"P12 age and sex cells do not reconcile for {geoid}.")
            counts = tuple(cells[column] for column in COLUMNS)
            yield geoid, sum(counts[1:]), *counts
    if block_records:
        raise ValueError(f"Segment 6 is missing {len(block_records)} logical records for {state}.")


def stage_state(row: dict, fips: str, out: Path, points: Path) -> bool:
    state = row["state"]
    local_zip = out / f"{state}2020.dhc.zip"
    archive_url = row["archive_raw_url"]
    if not local_zip.is_file() and not archive_url:
        print(f"{state}: no usable archived URL in the inventory", flush=True)
        return False
    manifest = out / f"p12_archive_manifest_{fips}.tsv"
    target = out / f"p12_archive_blocks_{fips}.tsv.gz"
    if manifest.is_file() and target.is_file():
        with manifest.open(encoding="utf-8", newline="") as handle:
            saved, = csv.DictReader(handle, delimiter="\t")
        if saved["sha256"] == sha256(target) and saved["archive_url"] == archive_url:
            print(f"{state}: reused {saved['blocks']} validated block rows", flush=True)
            return True
    expected = read_block_geoids(points, fips)
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / target.name
        members = (f"{state}geo2020.dhc", f"{state}000062020.dhc")
        partial = False
        if not local_zip.is_file():
            local_zip = Path(tmp) / local_zip.name
            print(f"{state}: fetching its official DHC snapshot", flush=True)
            partial = fetch_ranges(archive_url, local_zip, members)
            if not partial:
                raise ValueError("Archive did not honor ZIP range retrieval. A verified local ZIP can also be staged.")
        archive_hash = "" if partial else sha256(local_zip)
        with ZipFile(local_zip) as source, gzip.GzipFile(staged, "w", mtime=0) as zipped, \
                io.TextIOWrapper(zipped, encoding="utf-8", newline="") as handle:
            if len(source.namelist()) != 45:
                raise ValueError("DHC archive does not contain the 44 segments and geographic header.")
            checksums = tuple(f"{source.getinfo(name).CRC:08x}" for name in members)
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(("geoid", "population_age65plus", *FIELDS))
            published = None
            block_count = block_total = block_older = 0
            for rec in read_records(source, state, fips, expected):
                if rec[0] == fips:
                    published = rec
                    continue
                writer.writerow(rec)
                block_count += 1
                block_older += rec[1]
                block_total += rec[2]
        if published is None or block_count != len(expected) or (block_older, block_total) != published[1:3]:
            raise ValueError(f"P12 block counts do not reconcile to the archived state totals for {state}.")
        staged.replace(target)
        result = {"state_fips": fips, "state": state, "file": target.name, "sha256": sha256(target),
                  "blocks": block_count, "block_total_population": block_total, "block_age65plus": block_older,
                  "published_total_population": published[2], "published_age65plus": published[1],
                  "archive_sha256": archive_hash, "archive_bytes": local_zip.stat().st_size,
                  "download_mode": "member_ranges" if partial else "full_archive",
                  "geography_crc32": checksums[0], "segment_6_crc32": checksums[1],
                  "census_url": row["original_url"], "archive_url": archive_url}
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerow(result)
    print(f"{state}: validated {block_count:,} P12 block rows", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", action="append", help="Two-letter postal abbreviation, repeatable.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--points", type=Path, default=POINTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    geography = json.loads(STUDY_GEOGRAPHY.read_text(encoding="utf-8"))["features"]
    state_fips = {f["properties"]["abbv"].lower(): f["properties"]["STATE_FIPS"] for f in geography
                  if f["properties"]["STATE_FIPS"] in STATES}
    with args.archives.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    selected = set(args.state or state_fips)
    if not selected <= state_fips.keys() or not selected <= {row["state"] for row in rows}:
        parser.error("Choose a study-state postal abbreviation listed in the archive inventory.")
    args.output.mkdir(parents=True, exist_ok=True)
    failed = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(stage_state, row, state_fips[row["state"]], args.output, args.points): row["state"]
                for row in rows if row["state"] in selected}
        for job in as_completed(jobs):
            try:
                if not job.result():
                    failed = True
            except (OSError, ValueError, BadZipFile, requests.RequestException) as error:
                print(f"{jobs[job]}: {error}", flush=True)
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
