#!/usr/bin/env python3
"""Download the 2020 Census P12 block counts through the public MCDC Dexter extract form."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
from html import unescape
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urljoin

import requests

from .fetch_ajpm_census_p12 import DEFAULT_OUT, FIELDS, STATES
from .stage_ajpm_census_blocks import read_block_geoids
from .stage_ajpm_census_dhc import POINTS, STUDY_GEOGRAPHY
from .stage_ajpm_regional import RESULTS, sha256

FORM = "https://mcdc.missouri.edu/cgi-bin/broker"
REFERENCE = RESULTS / "as_issued" / "census_2020_p12_state_reference.tsv"
MCDC_FIELDS = tuple(f"P12i{int(field[4:7])}" for field in FIELDS)
EXTRACT = re.compile(r"(/temp/dexter_\d+_extract\.csv)", re.IGNORECASE)
OBSERVATIONS = re.compile(r"([\d,]+)\s+rows/observations were selected")
COUNT = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)")


def parse_count(value: str) -> int:
    value = value.strip()
    if not COUNT.fullmatch(value):
        raise ValueError(f"Unexpected P12 count format: {value!r}.")
    return int(value.replace(",", ""))


def extract(state: str, out: Path, fips: str, points: Path, published: int, compact: bool) -> None:
    source = "mcdc_65plus" if compact else "mcdc"
    target = out / f"p12_{source}_blocks_{fips}.tsv.gz"
    manifest = out / f"p12_{source}_manifest_{fips}.tsv"
    if manifest.is_file() and target.is_file():
        with manifest.open(encoding="utf-8", newline="") as handle:
            previous, = csv.DictReader(handle, delimiter="\t")
        if previous["sha256"] == sha256(target) and int(previous["block_age65plus"]) == published:
            print(f"{state}: reused {previous['blocks']} validated block rows", flush=True)
            return
    variables = ("Over65",) if compact else MCDC_FIELDS
    dataset = "/data/dhc2020x" if compact else "/data/dhc2020"
    params = [("_PROGRAM", "apps.dexter.sas"), ("_SERVICE", "MCDC_long"), ("path", dataset),
              ("view", "0"), ("sasdset", f"{state}blocks"), ("dlm", "csv"), ("lst", "none"), ("dbfile", "none"),
              ("idv", "esriid"), *(("v", field) for field in variables)]
    print(f"{state}: requesting the {'65-plus' if compact else 'full-table'} P12 extract", flush=True)
    with requests.Session() as session:
        response = session.post(FORM, data=params, headers={"Connection": "close"}, timeout=(15, 180))
        response.raise_for_status()
        links = EXTRACT.findall(response.text)
        summary = unescape(re.sub(r"<[^>]*>", " ", response.text))
        matching_rows = OBSERVATIONS.findall(summary)
        if len(set(links)) != 1 or len(matching_rows) != 1:
            raise ValueError("MCDC did not return an unambiguous extraction link and row count.")
        extract_url = urljoin(FORM, links[0])
        print(f"{state}: server prepared {matching_rows[0]} rows, downloading P12 fields", flush=True)
        extraction = session.get(extract_url, headers={"Connection": "close"}, timeout=(15, 180))
        extraction.raise_for_status()
        raw = extraction.content
    expected = read_block_geoids(points, fips)
    if not expected or int(matching_rows[0].replace(",", "")) != len(expected):
        raise ValueError("MCDC record count differs from the verified block geography.")
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / target.name
        records = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        if tuple(next(records, ())) != ("esriid", *variables):
            raise ValueError("Unexpected field IDs in the MCDC extraction.")
        if not next(records, [""])[0].strip().startswith("Geographic Code Identifier"):
            raise ValueError("MCDC extract does not have the expected label row.")
        blocks = total = older = 0
        with gzip.GzipFile(stage, "w", mtime=0) as zipped, io.TextIOWrapper(zipped, encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(("geoid", "population_age65plus", *(() if compact else FIELDS)))
            for row in records:
                if len(row) != len(variables) + 1 or row[0] not in expected:
                    raise ValueError(f"Unexpected or duplicate block GEOID in {state}.")
                geoid, *values = row
                expected.remove(geoid)
                counts = tuple(map(parse_count, values))
                age65plus = counts[0] if compact else sum(counts[1:])
                if min(counts) < 0 or (not compact and age65plus > counts[0]):
                    raise ValueError(f"Invalid population counts for block {geoid}.")
                writer.writerow((geoid, age65plus, *(() if compact else counts)))
                blocks += 1
                total += counts[0]
                older += age65plus
        if expected or older != published:
            raise ValueError("Extract does not reconcile to the official GEOIDs and published P12 age-65-plus total.")
        stage.replace(target)
        info = {"state_fips": fips, "state": state, "file": target.name, "blocks": blocks,
                "block_total_population": "" if compact else total,
                "block_age65plus": older, "published_age65plus": published, "sha256": sha256(target),
                "extract_sha256": hashlib.sha256(raw).hexdigest(), "extract_url": extract_url, "form_url": FORM,
                "form_fields": json.dumps(params, separators=(",", ":"))}
        with manifest.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(info), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerow(info)
    print(f"{state}: validated {blocks:,} P12 block rows", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", action="append", help="Two-letter postal abbreviation, repeatable.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--compact", action="store_true", help="Retrieve the documented P12-derived Over65 sum only.")
    parser.add_argument("--points", type=Path, default=POINTS)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    features = json.loads(STUDY_GEOGRAPHY.read_text(encoding="utf-8"))["features"]
    scope = {f["properties"]["abbv"].lower(): f["properties"]["STATE_FIPS"] for f in features
             if f["properties"]["STATE_FIPS"] in STATES}
    states = list(dict.fromkeys(args.state)) if args.state else sorted(scope)
    if not set(states) <= scope.keys():
        parser.error("Choose a South or West study-state postal abbreviation.")
    with args.reference.open(encoding="utf-8", newline="") as f:
        reference = {row["state_fips"]: int(row["population_age65plus"]) for row in csv.DictReader(f, delimiter="\t")}
    args.output.mkdir(parents=True, exist_ok=True)
    failed = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(extract, state, args.output, scope[state], args.points, reference[scope[state]], args.compact): state
                for state in states}
        for job in as_completed(jobs):
            try:
                job.result()
            except (OSError, ValueError, requests.RequestException) as error:
                print(f"{jobs[job]}: {error}", flush=True)
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
