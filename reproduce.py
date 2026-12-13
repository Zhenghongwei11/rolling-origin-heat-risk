#!/usr/bin/env python3
"""Reproduce the regional heat mortality models and outreach comparisons."""

from __future__ import annotations

import argparse
from io import StringIO
from pathlib import Path

import pandas as pd

from scripts.figures import outreach_figures as figures
from scripts.pipeline import mortality_feasibility
from scripts.pipeline import outreach, outreach_comparison, outreach_sensitivity
from scripts.pipeline import regional_analysis as extension


ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "data"
NWS_INPUTS = INPUTS / "nws"
REFERENCE = ROOT / "results" / "tables"
PERIODS = ("2022–2024", "2025_heldout", "2022–2025")
CAL_COLUMNS = [
    "region", "mmwr_year", "mmwr_week", "target_week", "forecast_score", "forecast_tmax",
    "scheduled_share", "first_qualifying_cutoff_notice_utc", "severity", "candidate",
]
WEEK_KEYS = ["region", "mmwr_year", "mmwr_week"]
SCENARIO = ["cap", "target", "inclusive", "region"]
TABLE_KEYS = {
    "threshold_decisions.tsv": [*SCENARIO, "year", "week", "rule"],
    "threshold_summary.tsv": [*SCENARIO, "rule"],
    "threshold_pairs.tsv": [*SCENARIO, "first", "second"],
    "outreach_rule_decisions.tsv": [*WEEK_KEYS, "cap", "rule"],
    "outreach_rule_summary.tsv": ["cap", "region", "period", "rule"],
    "outreach_rule_pairs.tsv": ["cap", "region", "period", "baseline", "comparison"],
    "outreach_missed_starts.tsv": [*WEEK_KEYS, "cap", "rule"],
    "model_ledger_2022_2025.tsv": [*WEEK_KEYS, "model"],
    "model_summary_2022_2025.tsv": ["period", "model"],
    "nbm_forecast_skill_2021_2025.tsv": ["region", "period"],
    "paired_panel_2022_2025.tsv": WEEK_KEYS,
    "nws_severity_reach_matrix.tsv": ["period", "nws_rule"],
    "outreach_decisions_2022_2025.tsv": WEEK_KEYS,
    "outreach_2022_2025_summary.tsv": ["period", "rule"],
    "outreach_cap_sensitivity_2022_2025.tsv": ["cap_per_region_season", "period", "rule"],
    "w92_2018_2025_sensitivity.tsv": ["scenario", "model"],
    "sentinel_states_concordance.tsv": ["region", "sentinel_state"],
    "regional_outcome_feasibility.tsv": ["region", "evaluation_year"],
}


def read_tsv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", float_precision="round_trip", **kwargs)


def regional_feasibility(outcomes: pd.DataFrame) -> pd.DataFrame:
    saved_years = mortality_feasibility.EVAL_YEARS
    try:
        mortality_feasibility.EVAL_YEARS = range(2021, 2026)
        return mortality_feasibility.audit_definition(outcomes, "any_mention_x30_or_t67")
    finally:
        mortality_feasibility.EVAL_YEARS = saved_years


def replay_all(panel: pd.DataFrame, calibration: pd.DataFrame) -> pd.DataFrame:
    decisions = []
    for (region, year), season in panel.groupby(["region", "mmwr_year"], sort=True):
        historical = calibration[calibration.region.eq(region) & calibration.mmwr_year.lt(year)]
        policy = outreach.calibrate(historical)
        decisions.append(outreach.replay(season, policy).assign(
            calibration_years=",".join(str(y) for y in policy["years"]),
        ))
    return pd.concat(decisions, ignore_index=True)


def verify_table(name: str, frame: pd.DataFrame) -> None:
    expected = read_tsv(REFERENCE / name)
    normalized = pd.read_csv(StringIO(frame.to_csv(sep="\t", index=False)), sep="\t")
    keys = TABLE_KEYS[name]
    pd.testing.assert_frame_equal(
        normalized[expected.columns].sort_values(keys).reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
        check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-10,
        obj=name,
    )


def reproduce() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    outcomes = read_tsv(INPUTS / "regional_outcomes.tsv", parse_dates=["target_week"], dtype={"deaths": "Int64"})
    exposures = read_tsv(INPUTS / "regional_temperatures.tsv", parse_dates=["target_week"])
    w92 = read_tsv(INPUTS / "regional_w92_status.tsv")
    states = read_tsv(INPUTS / "sentinel_state_outcomes.tsv")
    ledger, oos, models, skill, _, w92_summary = extension.evaluate_regional_models(outcomes, exposures, w92)
    archived_nws = pd.concat(
        [outreach.read_nws(NWS_INPUTS / name) for name in ("as_issued", "heldout_2025")],
        ignore_index=True,
    )
    forecast = ledger[ledger.model.eq(outreach.FORECAST)].rename(columns={"score": "forecast_score"})
    panel = forecast[WEEK_KEYS + ["target_week", "deaths", "status", "event_threshold", "high",
                                  "forecast_score", "forecast_tmax"]].merge(
        archived_nws, on=outreach.KEYS, how="outer", validate="one_to_one", indicator=True,
    )
    if not panel._merge.eq("both").all():
        raise ValueError("The forecast and alert calendars differ.")
    panel = outreach.qualify_weeks(panel.drop(columns="_merge"))
    calibration_path = INPUTS / "calibration_2021.tsv"
    initial_scores = read_tsv(calibration_path, parse_dates=["target_week"])
    # Read all years at the same precision so matching coverage ratios remain tied.
    calibration = pd.concat([initial_scores[CAL_COLUMNS], panel[CAL_COLUMNS]], ignore_index=True)
    decisions = replay_all(panel, calibration)
    by_period = (decisions[decisions.mmwr_year.lt(2025)], decisions[decisions.mmwr_year.eq(2025)], decisions)
    outreach_summary = pd.DataFrame([
        row for period, weeks in zip(PERIODS, by_period)
        for row in extension.outreach_period_metrics(weeks, period)
    ])
    cap_sensitivity = extension.build_cap_sensitivity(calibration, panel)
    # Preserve exact ties between the calibration shares and the recomputed population ratios.
    comparison = outreach_comparison.compare(initial_scores, panel, exposures, decisions, cap_sensitivity)
    sensitivity = outreach_sensitivity.sensitivity(
        initial_scores, panel, exposures, comparison["outreach_rule_decisions.tsv"])
    return {
        **sensitivity,
        **comparison,
        "model_ledger_2022_2025.tsv": ledger,
        "model_summary_2022_2025.tsv": models,
        "nbm_forecast_skill_2021_2025.tsv": skill,
        "paired_panel_2022_2025.tsv": panel,
        "nws_severity_reach_matrix.tsv": extension.build_severity_reach_matrix(panel),
        "outreach_decisions_2022_2025.tsv": decisions,
        "outreach_2022_2025_summary.tsv": outreach_summary,
        "outreach_cap_sensitivity_2022_2025.tsv": cap_sensitivity,
        "w92_2018_2025_sensitivity.tsv": w92_summary,
        "sentinel_states_concordance.tsv": extension.summarize_sentinel_states(ledger, decisions, states),
        "regional_outcome_feasibility.tsv": regional_feasibility(outcomes),
    }, oos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Also write regenerated tables and figures.")
    args = parser.parse_args()
    tables, oos = reproduce()
    for name, frame in tables.items():
        verify_table(name, frame)
    print(f"{len(tables)} model, outreach, and sensitivity tables reproduced.")
    if args.output:
        output = args.output.resolve()
        if any(output == folder or output.is_relative_to(folder)
               for folder in (INPUTS, ROOT / "results")) or output == ROOT:
            raise ValueError("Choose a separate output directory.")
        tables_dir = output / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.to_csv(tables_dir / name, sep="\t", index=False)
        oos.to_csv(tables_dir / "calibration_oos_scores.tsv", sep="\t", index=False)
        figures.configure_style()
        figures.make_figure1(tables_dir, output / "figures")
        figures.make_figure2(tables_dir, output / "figures")


if __name__ == "__main__":
    main()
