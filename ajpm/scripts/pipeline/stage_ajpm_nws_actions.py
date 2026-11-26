#!/usr/bin/env python3
"""Index original heat VTEC actions and audit their links to 2022 event geometry."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta, timezone
import hashlib
import io
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd

from .audit_ajpm_nws_samples import HEAT, VTEC, zones
from .fetch_ajpm_nws import ARCHIVE, FILTERS, MEMBER
from .fetch_ajpm_nws_geometry import FOLDER, INVENTORY, STATES, STOP, START, days
from .stage_ajpm_regional import HEAT_SEASON, RESULTS, mmwr_start, sha256

OUT = RESULTS / "as_issued"
ORIGINAL_INVENTORY = OUT / "nws_original_coverage.tsv"
YEARS = (2022, 2023, 2024)
KEYS = ["year", "office", "code", "event", "ugc"]
REGION = {state: region.title() for region in ("south", "west") for state in STATES[region]}
WMO = re.compile(r"^([A-Z0-9]{6}) ([A-Z]{4}) (\d{6})(?: [A-Z]{3})?\s*$", re.MULTILINE)


def verified_archives(manifest: Path, folder: Path):
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows or len({row["file"] for row in rows}) != len(rows):
        raise ValueError(f"Expected distinct file names in {manifest}.")
    for row in rows:
        path = folder / row["file"]
        if path.parent != folder or sha256(path) != row["sha256"]:
            raise ValueError(f"Archive does not match the frozen inventory: {path}")
        yield path, row


def original_actions(manifest: Path, folder: Path, *, years=YEARS, filters=None, heat_codes=HEAT) -> tuple[pd.DataFrame, int]:
    filter_codes = tuple(FILTERS.values()) if filters is None else filters
    expected = {
        (filter_code, day)
        for year in years for filter_code in filter_codes
        for day in days(mmwr_start(year, HEAT_SEASON.start).date() - timedelta(days=14),
                        mmwr_start(year, HEAT_SEASON.stop).date())
    }
    covered = set()
    seen = {}
    records = []
    for path, row in verified_archives(manifest, folder):
        first, stop = map(date.fromisoformat, (row["start_utc"], row["stop_exclusive_utc"]))
        scope = {(row["filter"], day) for day in days(first, stop)}
        if not scope or scope & covered:
            raise ValueError(f"Empty or overlapping original-product window: {path}")
        covered.update(scope)
        with ZipFile(path) as archive:
            if len(archive.infolist()) != int(row["products"]):
                raise ValueError(f"Unexpected product count: {path}")
            for item in archive.infolist():
                member = MEMBER.fullmatch(item.filename)
                if member is None:
                    raise ValueError(f"Unexpected original-product name: {item.filename}")
                sent = datetime.strptime(member[2], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
                if not first <= sent.date() < stop:
                    raise ValueError(f"Original product lies outside its window: {item.filename}")
                raw = archive.read(item)
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen:
                    if seen[digest] != sent:
                        raise ValueError(f"Identical products are assigned different issue times: {item.filename}")
                    continue
                seen[digest] = sent
                text = raw.decode("latin-1").replace("\r", "")
                header = WMO.search(text)
                for number, segment in enumerate(text.split("$$"), start=1):
                    actions = [entry for entry in VTEC.findall(segment) if entry[2] in heat_codes]
                    if not actions:
                        continue
                    if header is None or header[3] != sent.strftime("%d%H%M"):
                        raise ValueError(f"WMO issue minute disagrees with the archive: {item.filename}")
                    for ugc in zones(segment):
                        if ugc[:2] not in REGION:
                            continue
                        for action, issuer, code, event, start, end in actions:
                            records.append((sent.year, issuer[1:], code, event, ugc, REGION[ugc[:2]], sent,
                                            action, start, end, path.name, item.filename, number, digest,
                                            " ".join(header.groups())))
    if covered != expected:
        raise ValueError(f"IEM input coverage differs from the specified protocol: {len(covered ^ expected)} filter-days.")
    actions = pd.DataFrame.from_records(records, columns=[
        *KEYS, "region", "issue_utc", "action", "start_vtec", "end_vtec",
        "text_archive", "product_member", "segment", "product_sha256", "wmo_header",
    ])
    if actions.empty:
        raise ValueError("No study-region heat VTEC actions were recovered.")
    return actions.sort_values([*KEYS, "issue_utc", "product_sha256", "segment"]), len(seen)


def geometry_keys(manifest: Path, folder: Path) -> pd.DataFrame:
    covered = {region: set() for region in STATES}
    records = []
    for path, row in verified_archives(manifest, folder):
        first, stop = map(date.fromisoformat, (row["start_utc"], row["stop_exclusive_utc"]))
        scope = row["region_filter"]
        covered[scope].update(days(first, stop))
        with ZipFile(path) as archive:
            name, = [member for member in archive.namelist() if member.endswith(".csv")]
            attributes = list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))
            if len(attributes) != int(row["polygon_rows"]):
                raise ValueError(f"Geometry attribute count differs from the inventory: {path}")
            for record in attributes:
                ugc = record["NWS_UGC"]
                if ugc[:2] not in STATES[scope] or record["GTYPE"] != "C":
                    raise ValueError(f"Geometry record falls outside its assigned area: {path}")
                records.append((int(record["VTEC_YEAR"]), record["WFO"], f"{record['PHENOM']}.{record['SIG']}",
                                record["ETN"].zfill(4), ugc, path.name))
    if covered["south_west"] | (covered["south"] & covered["west"]) != days(START, STOP):
        raise ValueError("The 2022 geometry inventory does not cover the planned study dates in both regions.")
    return pd.DataFrame.from_records(records, columns=[*KEYS, "geometry_archive"])


def link_geometry(actions: pd.DataFrame, geometry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    first = (actions.loc[actions.year.eq(2022)]
             .drop_duplicates(KEYS)[[*KEYS, "region", "issue_utc", "action", "product_member"]])
    keys = geometry.groupby(KEYS, as_index=False).geometry_archive.agg(lambda names: ";".join(sorted(set(names))))
    linked = first.merge(keys, how="left", on=KEYS, validate="one_to_one")
    linked["has_event_polygon"] = linked.geometry_archive.notna()
    summary = linked.groupby(["region", "code"], as_index=False).agg(
        event_zones=("ugc", "size"), matched_event_polygons=("has_event_polygon", "sum"),
    )
    summary["unmatched_event_zones"] = summary.event_zones - summary.matched_event_polygons
    return summary, linked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    actions, products = original_actions(ORIGINAL_INVENTORY, ARCHIVE)
    geometry = geometry_keys(INVENTORY, FOLDER)
    summary, linked = link_geometry(actions, geometry)
    args.output.mkdir(parents=True, exist_ok=True)
    actions.to_csv(args.output / "nws_original_actions.tsv.gz", sep="\t", index=False,
                   compression={"method": "gzip", "mtime": 0})
    summary.to_csv(args.output / "nws_2022_geometry_link_summary.tsv", sep="\t", index=False)
    linked.to_csv(args.output / "nws_2022_geometry_links.tsv", sep="\t", index=False)
    print(f"Indexed {len(actions):,} zone-level actions from {products:,} distinct archive products.")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
