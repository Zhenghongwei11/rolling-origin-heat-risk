#!/usr/bin/env python3
"""Acquire original NWS heat products from IEM in bounded UTC batches."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from zipfile import BadZipFile, ZipFile

import requests

from .stage_ajpm_regional import DATA, HEAT_SEASON, RESULTS, mmwr_start, sha256

API = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
ARCHIVE = DATA / "as_issued" / "nws_original"
MANIFEST = RESULTS / "as_issued" / "nws_original_manifest.tsv"
FILTERS = {"advisory": "HT.Y", "excessive_heat": ".EH."}
MEMBER = re.compile(r"(NPW[A-Z0-9]{3})_(\d{12})\.txt")
LIMIT = 9999


def batches(start: date, stop: date, days: int):
    while start < stop:
        end = min(start + timedelta(days=days), stop)
        for kind in FILTERS:
            yield start, end, kind
        start = end


def archive_name(start: date, stop: date, kind: str) -> str:
    return f"{start:%Y%m%d}_{stop:%Y%m%d}_{kind}.zip"


def cached_batches(folder: Path, start: date, stop: date, kind: str):
    if (folder / archive_name(start, stop, kind)).is_file():
        yield start, stop, kind
        return
    if stop - start > timedelta(days=1):
        middle = start + (stop - start) // 2
        yield from cached_batches(folder, start, middle, kind)
        yield from cached_batches(folder, middle, stop, kind)


def validate(path: Path, start: date, stop: date, kind: str) -> tuple[int, int]:
    marker = FILTERS[kind].encode("ascii")
    file_count = 0
    exact_count = 0
    with ZipFile(path) as archive:
        for info in archive.infolist():
            name = MEMBER.fullmatch(info.filename)
            if name is None:
                raise ValueError(f"Unexpected original-product filename: {info.filename}")
            issue = datetime.strptime(name[2], "%Y%m%d%H%M")
            if not start <= issue.date() < stop:
                raise ValueError(f"Product outside its UTC retrieval batch: {info.filename}")
            raw = archive.read(info)
            if marker not in raw or not re.search(rb"^" + name[1].encode("ascii") + rb"[ \r]*$", raw, re.M):
                raise ValueError(f"Product text disagrees with its archive identity or filter: {info.filename}")
            file_count += 1
            exact_count += int((b".HT.Y." in raw) if kind == "advisory" else (b".EH.W." in raw or b".EH.A." in raw))
        if file_count >= LIMIT:
            raise ValueError("Possible service limit reached. Use a smaller retrieval window.")
    return file_count, exact_count


def fetch(folder: Path, start: date, stop: date, kind: str, timeout: int, *, allow_download: bool = True) -> dict:
    name = archive_name(start, stop, kind)
    path = folder / name
    url = API + "?" + urlencode({
        "pil": "NPW", "fmt": "zip", "limit": LIMIT, "matches": FILTERS[kind],
        "sdate": f"{start}T00:00Z", "edate": f"{stop}T00:00Z",
    })
    status = "cached"
    if not path.exists():
        if not allow_download:
            raise FileNotFoundError(path)
        with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as temporary:
            staged = Path(temporary.name)
        try:
            with requests.get(url, stream=True, timeout=(15, timeout)) as response:
                response.raise_for_status()
                media = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
                if media not in {"application/octet-stream", "application/zip", "application/x-zip-compressed"}:
                    raise ValueError("Expected a ZIP from the AFOS archive service.")
                with staged.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=128 * 1024):
                        handle.write(chunk)
            counts = validate(staged, start, stop, kind)
            staged.replace(path)
            status = "downloaded"
        finally:
            staged.unlink(missing_ok=True)
    else:
        counts = validate(path, start, stop, kind)
    return {"start_utc": start, "stop_exclusive_utc": stop, "filter": FILTERS[kind], "file": name,
            "products": counts[0], "exact_heat_products": counts[1], "bytes": path.stat().st_size,
            "sha256": sha256(path), "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": status, "url": url}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=(2022, 2023, 2024), action="append")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--stop", type=date.fromisoformat)
    parser.add_argument("--kind", choices=FILTERS, action="append")
    parser.add_argument("--days", type=int, default=14, choices=range(1, 15))
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    parser.add_argument("--read-timeout", type=int, default=120)
    parser.add_argument("--output", type=Path, default=ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--inventory", action="store_true", help="Validate completed archives and split retries without network requests.")
    args = parser.parse_args()
    if args.start is not None or args.stop is not None:
        if not args.start or not args.stop or args.start >= args.stop or args.year:
            parser.error("Use an increasing --start and --stop range or select --year.")
        windows = [(args.start, args.stop)]
    else:
        windows = [(mmwr_start(year, HEAT_SEASON.start).date() - timedelta(days=14),
                    mmwr_start(year, HEAT_SEASON.stop).date()) for year in sorted(set(args.year or (2022, 2023, 2024)))]
    selected = [batch for start, stop in windows for batch in batches(start, stop, args.days)
                if not args.kind or batch[2] in args.kind]
    expected_days = sum((stop - start).days for start, stop, _ in selected)
    if args.inventory:
        selected = [cached for batch in selected for cached in cached_batches(args.output, *batch)]
    args.output.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(fetch, args.output, *key, args.read_timeout,
                               allow_download=not args.inventory): key for key in selected}
        for result in as_completed(pending):
            start, stop, kind = pending[result]
            try:
                row = result.result()
            except (requests.RequestException, ValueError, OSError, BadZipFile) as error:
                failed += 1
                print(f"{start} {stop} {kind} failed: {error}", flush=True)
                continue
            rows.append(row)
            print(f"{start} {stop} {kind} {row['status']} {row['products']} products", flush=True)
    if rows:
        rows.sort(key=lambda row: (row["start_utc"], row["stop_exclusive_utc"], row["filter"]))
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=args.manifest.parent, delete=False) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        Path(handle.name).replace(args.manifest)
    verified_days = sum((row["stop_exclusive_utc"] - row["start_utc"]).days for row in rows)
    print(f"Verified {len(rows)}/{len(selected)} batches and {verified_days}/{expected_days} filter-days.", flush=True)
    return int(bool(failed) or verified_days != expected_days)


if __name__ == "__main__":
    raise SystemExit(main())
