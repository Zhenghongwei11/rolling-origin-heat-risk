#!/usr/bin/env python3
"""Compare the ascertainability of regional heat-mortality outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .stage_ajpm_regional import (
    DATA,
    HEAT_SEASON,
    RESULTS,
    SOURCE,
    classify,
    cutoff_bounds,
    mmwr_start,
    read_outcomes,
    sha256,
)


YEARS = range(2018, 2025)
EVAL_YEARS = range(2021, 2025)
MCOD_SOURCE = DATA / "wonder_mcod_x30_or_t67_conus_regions_2018_2024.tsv"
OUTPUT = RESULTS / "mcod_feasibility"
KEYS = ["region", "mmwr_year", "mmwr_week"]


def compare_coverage(underlying: pd.DataFrame, multiple: pd.DataFrame) -> None:
    paired = underlying.merge(multiple, on=KEYS, suffixes=("_x30", "_mcod"), validate="one_to_one")
    if len(paired) != len(underlying) or len(paired) != len(multiple):
        raise ValueError("The extracts must cover the same region-weeks.")
    if paired[["status_x30", "status_mcod"]].eq("missing").any().any():
        raise ValueError("The extracts must include every heat-season week, including suppressed and zero counts.")
    # Check only what the published cells establish about nesting.
    x30_observed = paired.deaths_x30.fillna(1)
    mcod_upper = paired.deaths_mcod.fillna(9)
    if x30_observed.gt(mcod_upper).any():
        raise ValueError("The broader case definition cannot contain fewer deaths than X30 alone.")


def audit_definition(outcomes: pd.DataFrame, definition: str) -> pd.DataFrame:
    rows = []
    for region, regional in outcomes.groupby("region", sort=False):
        available = regional.target_week + pd.Timedelta(days=7) + pd.DateOffset(months=9)
        completed_season = available.groupby(regional.mmwr_year).transform("max")
        for year in EVAL_YEARS:
            issue = mmwr_start(year, HEAT_SEASON.start) - pd.Timedelta(hours=3)
            training = regional[completed_season.le(issue)]
            test = regional[regional.mmwr_year.eq(year)]
            lower, upper = cutoff_bounds(training)
            identifiable = lower == upper and lower > 9
            labels = classify(test, lower) if identifiable else None
            rows.append({
                "definition": definition,
                "region": region,
                "evaluation_year": year,
                "last_training_year": int(training.mmwr_year.max()),
                "training_weeks": len(training),
                "cutoff_lower": lower,
                "cutoff_upper": upper,
                "classifiable_season": identifiable,
                "observed_weeks": int(test.status.eq("observed").sum()),
                "suppressed_weeks": int(test.status.eq("suppressed").sum()),
                "high_weeks": int(labels.high.sum()) if identifiable else pd.NA,
                "known_episode_starts": int(labels.onset.sum()) if identifiable else pd.NA,
            })
    return pd.DataFrame(rows)


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--mcod", type=Path, default=MCOD_SOURCE)
    args.add_argument("--output", type=Path, default=OUTPUT)
    options = args.parse_args()
    underlying = read_outcomes(SOURCE, years=YEARS)
    multiple = read_outcomes(options.mcod, years=YEARS, multiple_cause=True)
    compare_coverage(underlying, multiple)
    yearly = pd.concat([
        audit_definition(underlying, "underlying_x30"),
        audit_definition(multiple, "any_mention_x30_or_t67"),
    ], ignore_index=True)
    summary_rows = []
    for definition, results in yearly.groupby("definition", sort=False):
        summary_rows.append({
            "definition": definition,
            "region_seasons": len(results),
            "observed_weeks": int(results.observed_weeks.sum()),
            "suppressed_weeks": int(results.suppressed_weeks.sum()),
            "classifiable_seasons": int(results.classifiable_season.sum()),
            "known_episode_starts": int(results.known_episode_starts.sum()),
        })
    summary = pd.DataFrame(summary_rows)
    options.output.mkdir(parents=True, exist_ok=True)
    yearly.to_csv(options.output / "by_region_and_season.tsv", sep="\t", index=False)
    summary.to_csv(options.output / "summary.tsv", sep="\t", index=False)
    manifest = {
        "training_source_years": list(YEARS),
        "evaluation_years": list(EVAL_YEARS),
        "training_outcome_lag_months": 9,
        "threshold_quantile": 0.90,
        "compared_region_week_pairs": len(underlying),
        "sources": {
            "underlying_x30": {"file": SOURCE.name, "sha256": sha256(SOURCE)},
            "any_mention_x30_or_t67": {"file": options.mcod.name, "sha256": sha256(options.mcod)},
        },
    }
    (options.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
