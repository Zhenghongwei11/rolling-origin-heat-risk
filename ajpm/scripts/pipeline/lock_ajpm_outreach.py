#!/usr/bin/env python3
"""Freeze or verify the regional outreach protocol before holdout outcomes are opened."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ajpm_weekly_input import sha256
from .audit_ajpm_mcod import MCOD_SOURCE, YEARS
from .stage_ajpm_as_issued import observed_weather
from .stage_ajpm_outreach import CAP, DESIGN, KEYS, REGIONS, ROOT, SOURCE, calibrate, historical_panel
from .stage_ajpm_regional import POPULATION, cutoff_bounds, read_outcomes, read_population
from .stage_ajpm_weekly import fit_count_risk, seasonal_terms

PROTOCOL = DESIGN.with_name("validation-protocol.md")
LOCK = DESIGN.with_name("validation-lock.json")
ARCHIVE_AUDIT = DESIGN.with_name("archive-availability-at-lock.json")


def frozen_model(history: pd.DataFrame) -> dict:
    threshold = cutoff_bounds(history)
    if threshold[0] != threshold[1] or threshold[0] <= 9:
        raise ValueError("The frozen outcome threshold must be identifiable above suppression.")
    if not np.isfinite(history.target_observed_tmax).all():
        raise ValueError("Incomplete historical temperatures for the frozen model.")
    center = history.mmwr_year.mean()
    climatology = history.groupby("mmwr_week").target_observed_tmax.mean()
    anomaly = history.target_observed_tmax - history.mmwr_week.map(climatology)
    scale = anomaly.std(ddof=0) or 1.0
    x = np.column_stack([seasonal_terms(history.mmwr_week), history.mmwr_year - center, anomaly / scale])
    y = history.deaths.to_numpy(dtype=float, na_value=np.nan)
    means, _ = fit_count_risk(x, x[0], y)
    design = np.column_stack([np.ones(len(x)), x])
    # The existing fitter returns fitted means. Their log uniquely determines the coefficients.
    log_means = np.log(means)
    coefficients, _, rank, _ = np.linalg.lstsq(design, log_means, rcond=None)
    if rank != design.shape[1] or not np.allclose(design @ coefficients, log_means, rtol=0, atol=1e-10):
        raise ValueError("The historical fitted means do not identify a reproducible prediction model.")
    return {"coefficients": coefficients.tolist(), "year_center": float(center), "scale": float(scale),
            "climatology": {str(week): float(value) for week, value in climatology.items()},
            "event_threshold": threshold[0]}


def predict(frame: pd.DataFrame, model: dict) -> np.ndarray:
    climatology = frame.mmwr_week.astype(str).map(model["climatology"])
    anomaly = (frame.forecast_tmax - climatology) / model["scale"]
    x = np.column_stack([np.ones(len(frame)), seasonal_terms(frame.mmwr_week),
                         frame.mmwr_year - model["year_center"], anomaly])
    return np.exp(x @ model["coefficients"])


def build_lock() -> dict:
    panel = historical_panel(SOURCE)
    outcomes = read_outcomes(MCOD_SOURCE, years=YEARS, multiple_cause=True)
    observed, observed_hashes = observed_weather(read_population(POPULATION))
    training = outcomes.loc[outcomes.region.isin(REGIONS)].merge(observed, on=KEYS, how="left",
                                                                validate="one_to_one")
    methods = {}
    for region in REGIONS:
        model = frozen_model(training.loc[training.region.eq(region)])
        reference = panel.loc[panel.region.eq(region)].copy()
        reference["forecast_score"] = predict(reference, model)
        policy = calibrate(reference)
        methods[region] = {"model": model, "policy": policy}
    scripts = sorted(Path(__file__).resolve().parent / name for name in (
        "ajpm_weekly_input.py", "audit_ajpm_mcod.py", "lock_ajpm_outreach.py", "stage_ajpm_as_issued.py",
        "stage_ajpm_outreach.py", "stage_ajpm_regional.py", "stage_ajpm_weekly.py", "validate_ajpm_2025.py"))
    files = scripts + [DESIGN, PROTOCOL, ARCHIVE_AUDIT, MCOD_SOURCE, POPULATION]
    files += [SOURCE / name for name in ("model_ledger.tsv", "model_inputs.json", "nws_population_provenance.json",
                                        "nws_weekly_population.tsv", "nws_weekly_notice_ledger.tsv.gz")]
    for archive in json.loads(ARCHIVE_AUDIT.read_text())["effective_zone_archives"]:
        path = ROOT / archive["file"]
        if sha256(path) != archive["sha256"]:
            raise ValueError(f"The dated zone archive changed since acquisition: {path}")
        files.append(path)
    return {"locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in files},
            "observed_weather_sha256": observed_hashes, "regions": methods,
            "training_years": list(YEARS), "independent_years": [2026, 2027],
            "earliest_2026_outcome_snapshot_date": "2027-04-15", "final_reporting_checkpoint": "2028-05-01",
            "archive_release_lag_weeks": 24, "minimum_candidate_starts": 8, "cap_per_region_season": CAP,
            "minimum_net_gain_without_more_slots_in_each_region_season": 2,
            "independent_mortality_outcomes_accessed": False}


def verify(lock: dict) -> None:
    for name, expected in lock["source_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"A frozen input differs from the lock: {name}")
    _, actual_weather = observed_weather(read_population(POPULATION))
    if lock["observed_weather_sha256"] != actual_weather:
        raise ValueError("An observed-weather input differs from the lock.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["freeze", "verify"])
    parser.add_argument("--lock", type=Path, default=LOCK)
    args = parser.parse_args()
    if args.operation == "freeze":
        serialized = json.dumps(build_lock(), indent=2, allow_nan=False)
        with args.lock.open("x") as target:
            target.write(serialized + "\n")
    else:
        verify(json.loads(args.lock.read_text()))
    print(f"{args.operation}: {args.lock}")


if __name__ == "__main__":
    main()
