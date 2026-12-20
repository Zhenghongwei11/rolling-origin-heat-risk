"""Reproduce the weekly outreach comparisons from aggregate inputs."""

import argparse
import csv
import hashlib
from pathlib import Path

import pandas as pd
from scripts.pipeline import weekly_outreach, summaries
from scripts.figures.outreach_timing import draw

ROOT = Path(__file__).resolve().parent


def reproduce(output):
    with (ROOT / "docs/DATA_MANIFEST.tsv").open() as file:
        for entry in csv.DictReader(file, delimiter="\t"):
            path = ROOT / entry["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Checksum mismatch for {entry['path']}")
    tables = output / "tables"
    weekly_outreach.run(tables)
    summaries.generate(tables)
    reference = ROOT / "results/tables"
    for path in sorted(reference.glob("*.tsv")):
        expected = pd.read_csv(path, sep="\t")
        actual = pd.read_csv(tables / path.name, sep="\t")
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-6, atol=1e-7, obj=path.name)
        print(f"{path.name} matched ({len(actual)} rows)")
    draw(output / "figures", tables)
    print(f"Figures and tables written to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "run")
    target = parser.parse_args().output.resolve()
    if target == ROOT / "results" or ROOT / "results" in target.parents:
        parser.error("Choose an output directory outside results/")
    reproduce(target)
