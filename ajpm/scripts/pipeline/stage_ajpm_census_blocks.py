#!/usr/bin/env python3
"""Validate and scope the 2020 Census block internal-point crosswalk."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .stage_ajpm_regional import DATA, RESULTS, STATE_REGION, sha256

FOLDER = DATA / "as_issued" / "census_2020_block_geography"
OUT = RESULTS / "as_issued"
SOURCE = "https://github.com/Public-Environmental-Data-Partners/ejamdata/releases/download/v4.2024.0/"
HASHES = {
    "blockid2fips.arrow": "d366cc9d79851a82bd483c3e89625f4e6aa91b100cccf5949836c183ff165ae6",
    "blockpoints.arrow": "942f824f48f293b0455b93ffa6ca16deff175cbfe7e84aabc046bb08c118636e",
}
TALLIES = "https://www2.census.gov/geo/docs/maps-data/data/geo_tallies2020/State_Block_Counts_2010_2020.txt"
US_AND_PR = 8_174_955
STATES = {fips for fips, region in STATE_REGION.items() if region in ("South", "West")}
SCHEMA = pa.schema([("geoid", pa.string()), ("intptlat", pa.float64()), ("intptlon", pa.float64())])


def read_block_geoids(points: Path, prefix: str) -> set[str]:
    suffix_length = 15 - len(prefix)
    rows = pq.read_table(points, columns=["geoid"], filters=[
        ("geoid", ">=", prefix + "0" * suffix_length),
        ("geoid", "<=", prefix + "9" * suffix_length),
    ])["geoid"]
    return set(rows.to_pylist())


def stage(folder: Path, out: Path) -> None:
    with (folder / "census_block_tallies.tsv").open(encoding="utf-8", newline="") as handle:
        expected = {row["state_fips"]: int(row["census_2020_blocks"]) for row in csv.DictReader(handle, delimiter="\t")}
    if expected.keys() != STATES:
        raise ValueError("Official Census tallies must cover the fixed study states and DC.")
    for name, digest in HASHES.items():
        if sha256(folder / name) != digest:
            raise ValueError(f"EJAM asset checksum differs from the published release for {name}.")

    out.mkdir(parents=True, exist_ok=True)
    target = out / "census_2020_block_internal_points.parquet"
    counts: Counter[str] = Counter()
    selected_states = pa.array(sorted(STATES))
    national_rows = 0
    out_of_scope_duplicates = 0
    last_geoid = ""
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / target.name
        with pa.memory_map(str(folder / "blockid2fips.arrow")) as id_source, \
                pa.memory_map(str(folder / "blockpoints.arrow")) as point_source, pq.ParquetWriter(staged, SCHEMA) as writer:
            ids, points = pa.ipc.open_file(id_source), pa.ipc.open_file(point_source)
            if ids.num_record_batches != points.num_record_batches:
                raise ValueError("Crosswalk and points contain different numbers of batches.")
            for index in range(ids.num_record_batches):
                fips, geo = ids.get_batch(index), points.get_batch(index)
                blockids, geoids = fips["blockid"], fips["blockfips"]
                sequence = np.arange(national_rows + 1, national_rows + len(fips) + 1)
                if not blockids.equals(geo["blockid"]) or not np.array_equal(blockids.to_numpy(), sequence):
                    raise ValueError("Point block IDs disagree with the contiguous FIPS crosswalk.")
                previous, following = geoids.slice(0, len(geoids) - 1), geoids.slice(1)
                if (geoids.null_count or not pc.all(pc.match_substring_regex(geoids, r"^[0-9]{15}$")).as_py()
                        or geoids[0].as_py() < last_geoid or not pc.all(pc.less_equal(previous, following)).as_py()):
                    raise ValueError("GEOIDs must be ordered 15-digit Census block codes.")
                duplicates = pc.filter(following, pc.equal(previous, following)).to_pylist()
                if geoids[0].as_py() == last_geoid:
                    duplicates.append(last_geoid)
                if any(geoid[:2] in STATES for geoid in duplicates):
                    raise ValueError("The source contains duplicate GEOIDs in the study scope.")
                out_of_scope_duplicates += len(duplicates)
                national_rows += len(fips)
                last_geoid = geoids[-1].as_py()
                prefixes = pc.utf8_slice_codeunits(geoids, 0, 2)
                keep = pc.is_in(prefixes, value_set=selected_states)
                selected = pc.filter(prefixes, keep)
                counts.update({item["values"]: item["counts"] for item in pc.value_counts(selected).to_pylist()})
                lat, lon = (pc.filter(geo[name], keep) for name in ("lat", "lon"))
                if not len(lat):
                    continue
                for coordinates, lower, upper in ((lat, 23, 50), (lon, -126, -65)):
                    values = coordinates.to_numpy()
                    if not np.all(np.isfinite(values) & (values >= lower) & (values <= upper)):
                        raise ValueError("An internal point falls outside the contiguous US coordinate range.")
                writer.write_batch(pa.record_batch([pc.filter(geoids, keep), lat, lon], schema=SCHEMA))
        if national_rows != US_AND_PR or dict(counts) != expected:
            raise ValueError(f"EJAM block coverage does not match Census tallies: {dict(counts)}")
        if pq.ParquetFile(staged).metadata.num_rows != sum(counts.values()):
            raise ValueError("Parquet row count differs from the verified study-scope count.")
        staged.replace(target)

    with (out / "census_2020_block_geography_coverage.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("state_fips", "region", "published_blocks", "validated_internal_points", "tallies_source"))
        for fips in sorted(STATES):
            writer.writerow((fips, STATE_REGION[fips], expected[fips], counts[fips], TALLIES))
    digest = sha256(target)
    with (out / "census_2020_block_geography_sources.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("file", "sha256", "source"))
        writer.writerows((name, hash_value, SOURCE + name) for name, hash_value in HASHES.items())
        writer.writerow(("census_block_tallies.tsv", sha256(folder / "census_block_tallies.tsv"), TALLIES))
        writer.writerow((target.name, digest, "Joined on the verified EJAM block ID and restricted to study GEOIDs"))
    print(f"Validated {sum(counts.values()):,} census blocks across {len(counts)} study jurisdictions.")
    print(f"Duplicate GEOIDs in source rows outside the study area: {out_of_scope_duplicates}")
    print(f"{target.name} SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=FOLDER)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    stage(args.input, args.output)
