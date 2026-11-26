#!/usr/bin/env python3
"""Verify that the assembled P12 inputs cover the full South and West study area."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from .fetch_ajpm_census_p12 import AGE_FIELDS, DEFAULT_OUT, FIELDS, STATES
from .stage_ajpm_census_blocks import read_block_geoids
from .stage_ajpm_regional import RESULTS, STATE_REGION, sha256

OUT = RESULTS / "as_issued"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def audit(folder: Path, out: Path) -> bool:
    counts = {row["state_fips"]: int(row["published_blocks"])
              for row in read_tsv(out / "census_2020_block_geography_coverage.tsv")}
    reference = {row["state_fips"]: row for row in read_tsv(out / "census_2020_p12_state_reference.tsv")}
    if counts.keys() != set(STATES) or reference.keys() != set(STATES):
        raise ValueError("Reference tables do not cover the entire study area.")

    inventory = []
    for fips in sorted(STATES):
        older = int(reference[fips]["population_age65plus"])
        age_bins = tuple(int(reference[fips][f"P012{int(field[4:7]):04d}"]) for field in AGE_FIELDS)
        options = {}
        expected = read_block_geoids(out / "census_2020_block_internal_points.parquet", fips)
        if len(expected) != counts[fips]:
            raise ValueError(f"Point GEOIDs differ from the official block count for state {fips}.")
        for source in ("archive", "mcdc", "mcdc_65plus"):
            manifest = folder / f"p12_{source}_manifest_{fips}.tsv"
            if not manifest.is_file():
                continue
            row, = read_tsv(manifest)
            path = folder / row["file"]
            if (row["state_fips"] != fips or path.parent != folder or sha256(path) != row["sha256"]
                    or int(row["blocks"]) != counts[fips] or int(row["block_age65plus"]) != older):
                raise ValueError(f"P12 source fails count, geography, or hash checks for state {fips}: {source}.")
            age = pd.read_csv(path, sep="\t", dtype={"geoid": str}).set_index("geoid")
            full = source != "mcdc_65plus"
            columns = ("population_age65plus", *FIELDS) if full else ("population_age65plus",)
            if (tuple(age.columns) != columns or len(age) != counts[fips] or not age.index.is_unique
                    or set(age.index) != expected or not age["population_age65plus"].ge(0).all()
                    or age["population_age65plus"].sum() != older
                    or (full and tuple(age.loc[:, list(AGE_FIELDS)].sum()) != age_bins)):
                raise ValueError(f"P12 age bins or block GEOIDs do not reconcile for state {fips}: {source}.")
            options[source] = age, row

        primary = next(iter(options), "")
        record = options[primary][1] if primary else {}
        if len(options) > 1:
            base = options[primary][0].sort_index()
            for alternative, _ in list(options.values())[1:]:
                if not base.loc[:, alternative.columns].equals(alternative.sort_index()):
                    raise ValueError(f"P12 sources differ in at least one field or block GEOID for state {fips}.")
        inventory.append({"state_fips": fips, "region": STATE_REGION[fips], "expected_blocks": counts[fips],
                          "validated_blocks": record.get("blocks", 0), "published_age65plus": older,
                          "block_age65plus": record.get("block_age65plus", ""), "source": primary,
                          "paired_source_check": "shared P12 fields equal for all blocks" if len(options) > 1 else "",
                          "file": record.get("file", ""), "sha256": record.get("sha256", "")})

    with (out / "census_2020_p12_coverage.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(inventory[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(inventory)
    supplied = [row for row in inventory if row["source"]]
    print(f"P12: {len(supplied)}/{len(inventory)} study jurisdictions; "
          f"{sum(int(r['validated_blocks']) for r in supplied):,} validated Census blocks.")
    if len(supplied) < len(inventory):
        print("Missing state FIPS: " + ", ".join(row["state_fips"] for row in inventory if not row["source"]))
    return len(supplied) == len(inventory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    raise SystemExit(0 if audit(args.input, args.output) else 1)
