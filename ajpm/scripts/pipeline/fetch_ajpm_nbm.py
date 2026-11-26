#!/usr/bin/env python3
"""Extract the fixed as-issued NBM Tmax fields and reduce them to state means."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import local
import time

import numpy as np
import rasterio
import requests
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.warp import transform, transform_geom
ROOT = Path(__file__).resolve().parents[2]
S3 = "https://noaa-nbm-grib2-pds.s3.amazonaws.com/"
STATE_BOUNDARIES = "https://services.arcgis.com/3xOwF6p0r7IHIjfn/ArcGIS/rest/services/states/FeatureServer/0"
BOUNDARY_FILE = ROOT / "data/raw/ajpm_regional/as_issued/census_2020_states_esri.geojson"
OUTPUT = ROOT / "results/ajpm_regional/as_issued"
LEADS = tuple(range(36, 181, 24))
REFERENCE = datetime(2021, 6, 26, 12, tzinfo=timezone.utc)
HTTP = local()


def get(key: str, byte_range: tuple[int, int] | None = None) -> tuple[bytes, str]:
    if not hasattr(HTTP, "session"):
        HTTP.session = requests.Session()
    url = S3 + key
    headers = {}
    if byte_range is not None:
        start, end = byte_range
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    for attempt in range(3):
        try:
            with HTTP.session.get(url, headers=headers, timeout=(12, 45), stream=True) as response:
                response.raise_for_status()
                if byte_range is None:
                    return response.content, response.headers.get("Last-Modified", "")
                if response.status_code != 206 or response.headers.get("Content-Range", "").split("/")[0] != f"bytes {start}-{end}":
                    raise ValueError(f"Unexpected GRIB byte range: {url}")
                payload = next(response.iter_content(chunk_size=end - start + 2), b"")
                if len(payload) != end - start + 1:
                    raise ValueError(f"Incomplete GRIB message: {url}")
                return payload, response.headers["Last-Modified"]
        except requests.HTTPError as error:
            if error.response.status_code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("Request retries exhausted.")


def read_grib_message(cycle: datetime, lead: int) -> tuple[bytes, dict]:
    stamp = cycle.strftime("%Y%m%d")
    key = f"blend.{stamp}/12/core/blend.t12z.core.f{lead:03d}.co.grib2"
    listing, _ = get(key + ".idx")
    lines = listing.decode("ascii").splitlines()
    signature = f":d={stamp}12:TMAX:2 m above ground:{lead - 12}-{lead} hour max fcst:"
    hits = [i for i, line in enumerate(lines) if line.endswith(signature)]
    if len(hits) != 1 or hits[0] + 1 >= len(lines):
        raise ValueError(f"Expected one indexed deterministic Tmax field: {key}")
    i = hits[0]
    start = int(lines[i].split(":")[1])
    stop = int(lines[i + 1].split(":")[1])
    payload, last_modified = get(key, (start, stop - 1))
    uploaded = parsedate_to_datetime(last_modified)
    if not cycle <= uploaded <= cycle + timedelta(hours=9):
        raise ValueError(f"Grid archive timestamp outside the allowed cycle window: {key}")
    return payload, {
        "key": key, "byte_start": start, "byte_end": stop - 1,
        "archive_timestamp": uploaded.isoformat(),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def verify_grib(raw: bytes, cycle: datetime, lead: int) -> bytes:
    if (raw[:4], raw[7], raw[-4:]) != (b"GRIB", 2, b"7777"):
        raise ValueError("Expected one complete GRIB2 message.")
    if int.from_bytes(raw[8:16], "big") != len(raw):
        raise ValueError("GRIB2 message size does not match the range downloaded.")
    sections = {}
    offset = 16
    while offset < len(raw) - 4:
        length = int.from_bytes(raw[offset:offset + 4], "big")
        if length < 5 or offset + length > len(raw) - 4:
            raise ValueError("Invalid GRIB2 section size.")
        section = raw[offset:offset + length]
        sections[section[4]] = section
        offset += length
    identification, grid, product = sections[1], sections[3], sections[4]
    reference = datetime(
        int.from_bytes(identification[12:14], "big"), *identification[14:19], tzinfo=timezone.utc
    )
    end = datetime(int.from_bytes(product[34:36], "big"), *product[36:41], tzinfo=timezone.utc)
    temperature_max = (
        int.from_bytes(product[7:9], "big"), product[9], product[10], product[22],
        product[23], int.from_bytes(product[24:28], "big"), product[46],
    )
    if (temperature_max != (8, 0, 4, 103, 0, 2, 2) or reference != cycle
            or end != cycle + timedelta(hours=lead)
            or product[17] != 1 or int.from_bytes(product[18:22], "big") != lead - 12):
        raise ValueError("GRIB2 metadata disagrees with the requested temperature or target period.")
    return grid


def state_geometries(raw: bytes) -> dict:
    collection = json.loads(raw)
    features = collection["features"]
    states = {
        f["properties"]["STATE_FIPS"]: f["geometry"]
        for f in features if f["geometry"]["type"] in {"Polygon", "MultiPolygon"}
    }
    if len(features) != len(states) or len(states) != 49 or {"02", "15"} & states.keys():
        raise ValueError("Expected 48 contiguous state polygons and DC.")
    return states


def grid_weights(dataset, states):
    params = dataset.crs.to_dict()
    if params.get("proj") != "lcc" or params["lat_1"] != params.get("lat_2", params["lat_1"]):
        raise ValueError("Expected the NBM tangent Lambert conformal CONUS grid.")
    shapes = [(transform_geom("EPSG:4326", dataset.crs, geometry), int(fips))
              for fips, geometry in states.items()]
    mask = rasterize(shapes, out_shape=dataset.shape, transform=dataset.transform, dtype="uint8")
    cells = np.flatnonzero(mask)
    rows, columns = np.unravel_index(cells, mask.shape)
    x, y = dataset.transform * (columns + .5, rows + .5)
    _, latitude = transform(dataset.crs, "EPSG:4326", x.tolist(), y.tolist())
    phi = np.deg2rad(latitude)
    standard = np.deg2rad(params["lat_1"])
    # Physical cell area is proportional to the inverse square of the Lambert scale.
    scale = (np.cos(standard) / np.cos(phi)
             * (np.tan(np.pi / 4 + standard / 2) / np.tan(np.pi / 4 + phi / 2)) ** np.sin(standard))
    fips_grid = mask.ravel()[cells]
    area = np.square(1 / scale)
    total = np.bincount(fips_grid, weights=area, minlength=57)
    if set(fips_grid) != set(map(int, states)) or not np.isfinite(area).all():
        raise ValueError("The NBM grid does not cover every expected state.")
    return cells, fips_grid, area, total


def state_means(dataset, weights) -> tuple[dict[str, float], float]:
    cells, fips, area, total = weights
    values = dataset.read(1, masked=True).reshape(-1)[cells].filled(np.nan)
    if dataset.tags(1).get("GRIB_UNIT") == "[K]":
        values = values - 273.15
    elif dataset.tags(1).get("GRIB_UNIT") != "[C]":
        raise ValueError("Unexpected forecast temperature units.")
    valid = np.isfinite(values) & (values >= -70) & (values <= 70)
    covered = np.bincount(fips[valid], weights=area[valid], minlength=len(total))
    weighted = np.bincount(fips[valid], weights=area[valid] * values[valid], minlength=len(total))
    states = np.flatnonzero(total)
    coverage = float(np.min(covered[states] / total[states]))
    if coverage < .95:
        raise ValueError(f"A state has less than 95 percent valid projected-area coverage ({coverage:.3f}).")
    return {f"{i:02}": float(weighted[i] / covered[i]) for i in states}, coverage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundaries", type=Path, default=BOUNDARY_FILE)
    parser.add_argument("--grid-sample", type=Path)
    parser.add_argument("--start-year", default=2021, type=int)
    parser.add_argument("--end-year", default=2024, type=int)
    parser.add_argument("--workers", default=4, type=int, choices=range(1, 9))
    parser.add_argument("--week", type=date.fromisoformat, action="append")
    parser.add_argument("--output", type=Path, default=OUTPUT / "nbm_weeks")
    args = parser.parse_args()
    geography = args.boundaries.read_bytes()
    states = state_geometries(geography)
    geo_hash = hashlib.sha256(geography).hexdigest()
    sample = args.grid_sample.read_bytes() if args.grid_sample else read_grib_message(REFERENCE, 36)[0]
    signature = verify_grib(sample, REFERENCE, 36)
    signature_hash = hashlib.sha256(signature).hexdigest()
    with rasterio.Env(GRIB_NORMALIZE_UNITS="NO"), MemoryFile(sample) as mem, mem.open() as dataset:
        weights = grid_weights(dataset, states)
    args.output.mkdir(parents=True, exist_ok=True)

    def extract(target):
        cycle = datetime.combine(target - timedelta(days=1), datetime.min.time(), timezone.utc).replace(hour=12)
        path = args.output / f"{target.isoformat()}.json"
        if path.exists():
            existing = json.loads(path.read_text())
            if existing["boundary_sha256"] != geo_hash or existing["forecast_grid_sha256"] != signature_hash:
                raise ValueError(f"Cached week uses another grid or geography: {path}")
            return target, "cached"
        means = []
        metadata = []
        for lead in LEADS:
            data, info = read_grib_message(cycle, lead)
            if verify_grib(data, cycle, lead) != signature:
                raise ValueError(f"NBM projection or grid changed: {info['key']}")
            with rasterio.Env(GRIB_NORMALIZE_UNITS="NO"), MemoryFile(data) as mem, mem.open() as dataset:
                avg, coverage = state_means(dataset, weights)
            means.append(avg)
            metadata.append(dict(info, lead_hours=lead, minimum_state_area_coverage=coverage))
        weekly = {fips: float(np.mean([daily[fips] for daily in means])) for fips in states}
        record = {
            "target_week": target.isoformat(), "cycle_utc": cycle.isoformat(),
            "boundary_url": STATE_BOUNDARIES, "boundary_sha256": geo_hash,
            "forecast_grid_sha256": signature_hash,
            "temperature_unit": "C", "state_means": weekly, "inputs": metadata,
        }
        with NamedTemporaryFile(mode="w", dir=args.output, delete=False) as handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
        Path(handle.name).replace(path)
        return target, "extracted"

    weeks = args.week
    if not weeks:
        weeks = []
        for year in range(args.start_year, args.end_year + 1):
            jan4 = date(year, 1, 4)
            mmwr_anchor = jan4 - timedelta(days=(jan4.weekday() + 1) % 7)
            weeks.extend(mmwr_anchor + timedelta(weeks=week - 1) for week in range(18, 40))
    if any(week.weekday() != 6 for week in weeks) or len(weeks) != len(set(weeks)):
        raise ValueError("Expected distinct MMWR start dates (Sundays).")
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = [(target, executor.submit(extract, target)) for target in weeks]
        for target, future in pending:
            try:
                _, status = future.result()
                print(f"{target} {status}", flush=True)
            except (OSError, ValueError, RuntimeError) as error:
                failed.append(target.isoformat())
                print(f"{target} failed: {error}", flush=True)
    print(f"{len(weeks) - len(failed)}/{len(weeks)} requested forecast weeks available.", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
