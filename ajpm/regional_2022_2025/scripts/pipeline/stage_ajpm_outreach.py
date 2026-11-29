#!/usr/bin/env python3
"""Replay two regional heat outreach policies under a common seasonal cap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ajpm_weekly_input import sha256
from .audit_ajpm_mcod import MCOD_SOURCE, YEARS
from .stage_ajpm_regional import RESULTS, read_outcomes
from .validate_ajpm_2025 import CAP

SOURCE = RESULTS / "as_issued"
OUT = RESULTS / "budget_matched_outreach"
ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "openspec/changes/add-budget-matched-heat-outreach-validation/design.md"
REGIONS = ("South", "West")
FORECAST = "season_trend_forecast_tmax"
KEYS = ["region", "target_week"]
CLASSES = {"HT.Y": 1, "EH.W": 2, "XH.W": 2}
POLICIES = ("nws_only", "nws_plus_mortality")


def qualify_weeks(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.sort_values(["region", "target_week"]).copy()
    grouped = frame.groupby(["region", "mmwr_year"], sort=False)
    previous_high = grouped.high.shift().astype("boolean")
    adjacent = grouped.target_week.diff().eq(pd.Timedelta(days=7))
    frame["onset"] = frame.high.astype("boolean") & (~previous_high).where(adjacent)
    frame["forecast_available"] = np.isfinite(frame.forecast_score)
    frame["nws_available"] = frame.scheduled_share.notna()
    frame["common_inputs"] = frame.forecast_available & frame.nws_available
    frame["candidate"] = frame.common_inputs & frame.scheduled_share.gt(0)
    return frame


def read_nws(source: Path) -> pd.DataFrame:
    population = pd.read_csv(source / "nws_weekly_population.tsv", sep="\t")
    action = population.loc[population.product_class.eq("action")].copy()
    action["target_week"] = pd.to_datetime(action.target_week, utc=True).dt.tz_localize(None)
    action["scheduled_share"] = action.age65plus_scheduled_at_cutoff / action.census_age65plus
    if (action.duplicated(KEYS).any() or not action.scheduled_share.between(0, 1).all()
            or not np.allclose(action.scheduled_share, action.share_age65plus_scheduled_at_cutoff)):
        raise ValueError("Invalid NWS population counts or shares.")
    notices = pd.read_csv(source / "nws_weekly_notice_ledger.tsv.gz", sep="\t")
    active = notices.loc[notices.active_schedule_at_cutoff & notices.code.isin(CLASSES)].copy()
    active["target_week"] = pd.to_datetime(active.target_week, utc=True).dt.tz_localize(None)
    decision = active.target_week.dt.tz_localize("UTC") - pd.Timedelta(hours=3)
    if (not pd.to_datetime(active.decision_utc, utc=True).eq(decision).all()
            or not pd.to_datetime(active.cutoff_version_utc, utc=True).le(decision).all()):
        raise ValueError("A notice did not meet the fixed weekly cutoff.")
    active["severity"] = active.code.map(CLASSES)
    highest = active.groupby(KEYS, as_index=False).severity.max()
    result = action[KEYS + ["scheduled_share", "first_qualifying_cutoff_notice_utc"]].merge(
        highest, on=KEYS, how="outer", validate="one_to_one")
    result["severity"] = result.severity.fillna(0).astype(int)
    if (result.scheduled_share.gt(0) & result.severity.eq(0)).any():
        raise ValueError("Positive NWS coverage lacks a qualifying notice.")
    return result


def historical_panel(source: Path) -> pd.DataFrame:
    model_path = source / "model_ledger.tsv"
    source_hashes = json.loads((source / "nws_population_provenance.json").read_text())["source_sha256"]
    for name in (model_path.name, "nws_weekly_notice_ledger.tsv.gz"):
        if sha256(source / name) != source_hashes[name]:
            raise ValueError(f"Historical input hash changed for {name}.")
    if sha256(MCOD_SOURCE) != json.loads((source / "model_inputs.json").read_text())["mortality_sha256"]:
        raise ValueError("Historical mortality snapshot differs from the model metadata.")
    model = pd.read_csv(model_path, sep="\t", parse_dates=["target_week", "issue_at_utc"])
    model = model.loc[model.model.eq(FORECAST)].copy()
    expected_issue = model.target_week.dt.tz_localize("UTC") - pd.Timedelta(hours=3)
    if not model.issue_at_utc.eq(expected_issue).all():
        raise ValueError("Historical model issue time differs from the outreach cutoff.")
    years = range(2022, 2025)
    outcomes = read_outcomes(MCOD_SOURCE, years=YEARS, multiple_cause=True)
    outcomes = outcomes.loc[outcomes.mmwr_year.isin(years) & outcomes.region.isin(REGIONS)].copy()
    thresholds = model[["region", "mmwr_year", "event_threshold"]].drop_duplicates()
    outcomes = outcomes.merge(thresholds, on=["region", "mmwr_year"], how="left", validate="many_to_one")
    if not outcomes.event_threshold.gt(9).all():
        raise ValueError("Historical onset classification requires thresholds above suppression.")
    outcomes["high"] = outcomes.deaths.ge(outcomes.event_threshold).astype("boolean")
    outcomes.loc[outcomes.status.eq("suppressed"), "high"] = False
    columns = KEYS + ["score", "forecast_tmax", "high", "onset", "deaths", "status"]
    paired = outcomes.merge(model[columns].rename(columns={"score": "forecast_score", "onset": "onset_archived"}), on=KEYS,
                            how="left", validate="one_to_one", suffixes=("", "_archived"))
    for label in ("deaths", "status", "high"):
        same = paired[label].eq(paired[f"{label}_archived"]).fillna(False)
        same |= paired[label].isna() & paired[f"{label}_archived"].isna()
        if not same.loc[paired.forecast_score.notna()].all():
            raise ValueError(f"Historical model and raw mortality disagree on {label}.")
    panel = qualify_weeks(paired.merge(read_nws(source), on=KEYS, how="left", validate="one_to_one"))
    if (len(panel) != 132 or panel.onset.sum() != 10 or panel.candidate.sum() != 77
            or not panel.onset.fillna(False).eq(panel.onset_archived).all()):
        raise ValueError("Historical panel differs from the verified counts or onset ledger.")
    return panel.drop(columns=[name for name in panel.columns if name.endswith("_archived")])


def midrank(reference: list[float], values: pd.Series) -> np.ndarray:
    lower = np.searchsorted(reference, values, side="left")
    upper = np.searchsorted(reference, values, side="right")
    return (lower + upper) / (2 * len(reference))


def policy_scores(frame: pd.DataFrame, policy: dict) -> pd.DataFrame:
    reach = midrank(policy["reach"], frame.scheduled_share)
    risk = midrank(policy["mortality_risk"], frame.forecast_score)
    priority = 2 * frame.severity
    return pd.DataFrame({"nws_only": priority + reach,
                         "nws_plus_mortality": priority + (reach + risk) / 2}, index=frame.index)


def calibrate(history: pd.DataFrame) -> dict:
    candidates = history.loc[history.candidate]
    years = sorted(int(year) for year in history.mmwr_year.unique())
    if candidates.empty:
        raise ValueError("Policy calibration needs at least one qualified warning week.")
    policy = {"years": years, "reach": sorted(candidates.scheduled_share.tolist()),
              "mortality_risk": sorted(candidates.forecast_score.tolist())}
    scores = policy_scores(candidates, policy)
    quota = CAP * len(years)
    policy["cutoff"] = {name: float(np.sort(scores[name])[-quota - 1]) if len(scores) > quota else None
                        for name in POLICIES}
    return policy


def replay(season: pd.DataFrame, policy: dict) -> pd.DataFrame:
    frame = season.sort_values("target_week").copy()
    scores = policy_scores(frame, policy).where(frame.candidate, axis=0)
    for name in POLICIES:
        cutoff = policy["cutoff"][name]
        passes = frame.candidate & (scores[name].gt(cutoff) if cutoff is not None else True)
        used = passes.cumsum()
        frame[f"{name}_score"] = scores[name]
        frame[f"{name}_cutoff"] = cutoff
        frame[f"{name}_selected"] = passes & used.le(CAP)
        frame[f"{name}_slots_before"] = (used - passes.astype(int)).clip(upper=CAP)
        frame[f"{name}_budget_exhausted"] = frame[f"{name}_slots_before"].eq(CAP)
    return frame


def historical_replay(panel: pd.DataFrame) -> pd.DataFrame:
    decisions = []
    for _, region in panel.groupby("region", sort=True):
        for year, season in region.groupby("mmwr_year", sort=True):
            earlier = region.loc[region.mmwr_year.lt(year)]
            policy = calibrate(season if earlier.empty else earlier)
            decisions.append(replay(season, policy).assign(
                evidence="calibration_diagnostic" if earlier.empty else "rolling_development",
                calibration_years=",".join(map(str, policy["years"]))))
    return pd.concat(decisions, ignore_index=True)


def summarize(frame: pd.DataFrame) -> dict:
    common = frame.common_inputs
    onsets = common & frame.onset.fillna(False)
    selected_base, selected_aug = (frame[f"{name}_selected"] for name in POLICIES)
    sole_base = int((onsets & selected_base & ~selected_aug).sum())
    sole_aug = int((onsets & selected_aug & ~selected_base).sum())
    common_starts = int(onsets.sum())
    candidate_starts = int((onsets & frame.candidate).sum())
    stats = {"weeks": len(frame), "common_input_weeks": int(common.sum()),
             "missing_weather_weeks": int((~frame.forecast_available).sum()),
             "missing_nws_weeks": int((~frame.nws_available).sum()),
             "unknown_high_weeks": int(frame.high.isna().sum()),
             "candidate_weeks": int(frame.candidate.sum()), "common_starts": common_starts,
             "candidate_starts": candidate_starts, "unknown_onset_weeks": int(frame.onset.isna().sum()),
             "both_starts": int((onsets & selected_base & selected_aug).sum()),
             "nws_only_unique_starts": sole_base, "nws_plus_mortality_unique_starts": sole_aug,
             "neither_starts": int((onsets & ~selected_base & ~selected_aug).sum()),
             "paired_start_difference": sole_aug - sole_base,
             "paired_capture_rate_difference": (sole_aug - sole_base) / common_starts if common_starts else None,
             "candidate_capture_rate_difference": (sole_aug - sole_base) / candidate_starts if candidate_starts else None,
             "both_selected_weeks": int((selected_base & selected_aug).sum()),
             "nws_only_unique_weeks": int((selected_base & ~selected_aug).sum()),
             "nws_plus_mortality_unique_weeks": int((selected_aug & ~selected_base).sum()),
             "discordant_selection_weeks": int((selected_base ^ selected_aug).sum())}
    for name, selected in zip(POLICIES, (selected_base, selected_aug)):
        stats[f"{name}_slots"] = int(selected.sum())
        stats[f"{name}_starts"] = int((selected & onsets).sum())
        stats[f"{name}_low_weeks"] = int((selected & frame.high.eq(False)).sum())
        stats[f"{name}_continuing_high_weeks"] = int((selected & frame.high.fillna(False) & frame.onset.eq(False)).sum())
        stats[f"{name}_unknown_onset_weeks"] = int((selected & frame.onset.isna()).sum())
    return stats


def publish(panel: pd.DataFrame, source: Path, output: Path) -> None:
    ledger = historical_replay(panel)
    overall = [summarize(frame) | {"evidence": evidence, "region": "South and West", "season": "pooled"}
               for evidence, frame in ledger.groupby("evidence", sort=True)]
    regional = [summarize(frame) | {"evidence": evidence, "region": region, "season": year}
                for (evidence, region, year), frame in ledger.groupby(["evidence", "region", "mmwr_year"])]
    tables = {"decisions.tsv": ledger, "summary.tsv": pd.DataFrame(overall + regional)}
    files = [source / name for name in ("model_ledger.tsv", "nws_weekly_notice_ledger.tsv.gz",
                                       "nws_weekly_population.tsv", "model_inputs.json",
                                       "nws_population_provenance.json")]
    files += [MCOD_SOURCE, DESIGN, Path(__file__).resolve()]
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / name, sep="\t", index=False)
    manifest = {"source_sha256": {path.name: sha256(path) for path in files},
                "output_sha256": {name: sha256(output / name) for name in tables},
                "cap_per_region_season": CAP, "decision_utc": "Saturday 21:00 UTC",
                "historical_scope": [2022, 2023, 2024]}
    (output / "historical_provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    publish(historical_panel(args.source), args.source, args.output)


if __name__ == "__main__":
    main()
