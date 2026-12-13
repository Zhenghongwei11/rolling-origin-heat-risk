#!/usr/bin/env python3
"""Evaluate regional heat forecasts and outreach through the 2025 holdout."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import outreach as outreach
from . import regional_model
from . import outreach_calibration
from .regional_inputs import (
    CODES,
    DATA,
    HEAT_SEASON,
    POPULATION,
    REGION_FIELD,
    RESULTS,
    STATE_REGION,
    aggregate_exposure,
    mmwr_start,
    parse_week,
    read_outcomes,
    read_population,
    read_weather,
    sha256,
)
from .forecast_alerts import compare

ROOT = Path(__file__).resolve().parents[2]
HELD_DATA = DATA / "heldout_2025"
MCOD_2025 = HELD_DATA / "wonder_mcod_x30_or_t67_conus_regions_2025.tsv"
W92_2025 = HELD_DATA / "wonder_mcod_x30_or_t67_and_w92_conus_regions_2025.tsv"
SENTINEL_MCOD = HELD_DATA / "wonder_mcod_sentinel_states_2022_2025.tsv"
HELD_ARTIFACTS = RESULTS / "heldout_2025"
OUT = RESULTS / "tables"
ACTION_CODES = ("HT.Y", "EH.W", "XH.W")
EXTENDED_YEARS = range(2018, 2026)
EXTENDED_EVAL_YEARS = range(2021, 2026)
SENTINEL_PAIRS = (("West", "Arizona"), ("South", "Texas"), ("West", "California"), ("South", "Florida"))


def read_2025_mcod(path: Path = MCOD_2025) -> pd.DataFrame:
    """Parse and validate the 2025 provisional regional MCOD (X30 or T67) export."""
    raw = path.read_text(encoding="utf-8-sig")
    geo = re.search(
        r'^"Occurrence States \(without Puerto Rico\): (.+?)^"Ten-Year Age Groups:',
        raw, re.M | re.S,
    )
    cause = re.search(r'^"MCD - ICD-10 Codes: (.+?)(?=^"[A-Za-z -]+:)', raw, re.M | re.S)
    codes = set(re.findall(r"\b(?:X\d{2}|T\d{2}(?:\.\d)?)\b", cause[1])) if cause else set()
    if (not geo or set(re.findall(r"\((\d{2})\)", geo.group(1))) != set(STATE_REGION)
            or codes != {"X30", *(f"T67.{d}" for d in range(10))} or " AND " in cause[1]
            or '"MMWR Year/Week: 2025 (provisional)"' not in raw
            or '"Ten-Year Age Groups: 65-74 years; 75-84 years; 85+ years"' not in raw
            or f'"Group By: {REGION_FIELD}; MMWR Year; MMWR Week"' not in raw):
        raise ValueError(f"Unexpected CDC WONDER criteria in {path}")
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if not row.get("MMWR Week"):
                continue
            wk = parse_week(row)
            if wk is None or wk[1] not in HEAT_SEASON:
                continue
            region = CODES[row[REGION_FIELD + " Code"]]
            val = row["Deaths"].strip().casefold()
            rows[(region, *wk)] = (
                (pd.NA, "suppressed") if val == "suppressed" else (int(val.replace(",", "")), "observed")
            )
    result = pd.DataFrame(
        [(reg, 2025, wk, mmwr_start(2025, wk), *rows[(reg, 2025, wk)])
         for reg in ("Northeast", "Midwest", "South", "West") for wk in HEAT_SEASON],
        columns=["region", "mmwr_year", "mmwr_week", "target_week", "deaths", "status"],
    )
    result["deaths"] = result.deaths.astype("Int64")
    return result


def parse_w92_table(path: Path, expected_year_text: str) -> pd.DataFrame:
    """Parse an (X30 or T67) AND W92 CDC WONDER table."""
    raw = path.read_text(encoding="utf-8-sig")
    criteria = raw.split('"MCD - ICD-10 Codes: AND"', 1)
    if (len(criteria) != 2 or '"MCD - ICD-10 Codes: W92 (' not in criteria[1]
            or any(code not in criteria[0] for code in (" X30", *(f"T67.{i} (" for i in range(10))))
            or f'"MMWR Year/Week: {expected_year_text}"' not in raw):
        raise ValueError(f"Unexpected W92 CDC WONDER query in {path}")
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            code_week = (row.get("MMWR Week Code") or "").strip()
            if "/" not in code_week:
                continue
            yr_s, wk_s = code_week.split("/")
            yr, wk = int(yr_s), int(wk_s)
            if wk not in HEAT_SEASON:
                continue
            reg = CODES[row[REGION_FIELD + " Code"]]
            val = row["Deaths"].strip().casefold()
            if val == "0":
                st, d = "zero", 0
            elif val == "suppressed":
                st, d = "suppressed", np.nan
            elif val.replace(",", "").isdigit():
                st, d = "observed", int(val.replace(",", ""))
            else:
                raise ValueError(f"Unexpected W92 count status at {reg} {yr}/{wk}: {val}")
            rows.append({"region": reg, "mmwr_year": yr, "mmwr_week": wk, "w92_status": st, "w92_deaths": d})
    return pd.DataFrame(rows)


def read_sentinel_states(path: Path = SENTINEL_MCOD) -> pd.DataFrame:
    """Parse state-level weekly heat-season MCOD counts for sentinel states (AZ, CA, FL, TX)."""
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            cw = (row.get("MMWR Week Code") or "").strip()
            if "/" not in cw:
                continue
            yr_s, wk_s = cw.split("/")
            yr, wk = int(yr_s), int(wk_s)
            if wk not in HEAT_SEASON:
                continue
            state = row["Occurrence State (without Puerto Rico)"].strip()
            val = row["Deaths"].strip().casefold()
            status = "suppressed" if val == "suppressed" else "observed"
            deaths = np.nan if val == "suppressed" else int(val.replace(",", ""))
            rows.append({
                "state": state, "mmwr_year": yr, "mmwr_week": wk,
                "state_deaths": deaths, "state_status": status,
            })
    return pd.DataFrame(rows)


def load_2025_nws_panel(l25_nbm: pd.DataFrame) -> pd.DataFrame:
    """Pair 2025 predictions with the local reconstruction of NWS coverage."""
    nws25 = outreach.read_nws(HELD_ARTIFACTS)
    panel = l25_nbm.rename(columns={"score": "forecast_score"}).merge(
        nws25, on=outreach.KEYS, how="outer", validate="one_to_one", indicator=True
    )
    expected = {(region, mmwr_start(2025, week)) for region in regional_model.REGIONS for week in HEAT_SEASON}
    if not panel._merge.eq("both").all() or set(panel[outreach.KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError("The 2025 NWS coverage and model predictions do not share the complete evaluation calendar.")
    panel = outreach.qualify_weeks(panel.drop(columns="_merge"))
    if not panel.common_inputs.all() or not panel.onset.fillna(False).equals(
        l25_nbm.set_index(outreach.KEYS).onset.reindex(
            pd.MultiIndex.from_frame(panel[outreach.KEYS])
        ).reset_index(drop=True).astype("boolean")
    ):
        raise ValueError("The paired 2025 calendar or episode labels differ from the model ledger.")
    return panel


def summarize_models_by_period(ledger: pd.DataFrame) -> pd.DataFrame:
    """Summarize standalone alert models across 2022-2024, held-out 2025, and pooled 2022-2025."""
    periods = (
        ("2022–2024", ledger[ledger.mmwr_year.le(2024)]),
        ("2025_heldout", ledger[ledger.mmwr_year.eq(2025)]),
        ("2022–2025", ledger),
    )
    rows = []
    for period_label, frame in periods:
        comp = compare(frame)
        disc = regional_model.compute_discrimination(frame)
        disc_sw = disc[disc.region.eq("South and West")]
        merged = comp.merge(disc_sw, on="model", how="left", suffixes=("", "_disc"))
        for r in merged.itertuples(index=False):
            _, s_lo, s_hi = regional_model.wilson_ci(int(r.onsets_captured), int(r.episodes_with_known_onset))
            _, h_lo, h_hi = regional_model.wilson_ci(int(r.high_weeks_alerted), int(r.high_weeks))
            rows.append({
                "period": period_label, "model": r.model, "weeks": int(r.weeks),
                "high_weeks": int(r.high_weeks), "episodes_with_known_onset": int(r.episodes_with_known_onset),
                "alerts": int(r.alerts), "onsets_captured": int(r.onsets_captured),
                "onset_capture": float(r.onset_capture), "onset_ci_low": s_lo, "onset_ci_high": s_hi,
                "high_weeks_alerted": int(r.high_weeks_alerted),
                "high_week_sensitivity": float(r.high_week_sensitivity),
                "high_week_sens_ci_low": h_lo, "high_week_sens_ci_high": h_hi,
                "false_alerts": int(r.false_alerts), "ppv": float(r.ppv),
                "ppv_ci_low": float(r.ppv_ci_low), "ppv_ci_high": float(r.ppv_ci_high),
                "auroc_high_week": float(r.auroc_high_week), "auprc_high_week": float(r.auprc_high_week),
            })
    return pd.DataFrame(rows)


def build_severity_reach_matrix(panel_22_25: pd.DataFrame) -> pd.DataFrame:
    """Evaluate NWS reach and severity combinations across 2022-2024, 2025, and 2022-2025."""
    periods = (
        ("2022–2024", panel_22_25[panel_22_25.mmwr_year.le(2024)]),
        ("2025_heldout", panel_22_25[panel_22_25.mmwr_year.eq(2025)]),
        ("2022–2025", panel_22_25),
    )
    rows = []
    for period_label, df in periods:
        rules = (
            ("All NWS >0% reach", df.scheduled_share.gt(0)),
            ("All NWS >1% reach", df.scheduled_share.gt(0.01)),
            ("All NWS >5% reach", df.scheduled_share.gt(0.05)),
            ("All NWS >10% reach", df.scheduled_share.gt(0.10)),
            ("All NWS >20% reach", df.scheduled_share.gt(0.20)),
            ("Advisory only (>0% reach)", df.severity.eq(1) & df.scheduled_share.gt(0)),
            ("Warning (EH.W/XH.W) >0% reach", df.severity.eq(2) & df.scheduled_share.gt(0)),
            ("Warning (EH.W/XH.W) >5% reach", df.severity.eq(2) & df.scheduled_share.gt(0.05)),
            ("Warning (EH.W/XH.W) >10% reach", df.severity.eq(2) & df.scheduled_share.gt(0.10)),
        )
        n_weeks = len(df)
        n_high = int(df.high.sum())
        n_starts = int(df.onset.sum())
        for rule_name, mask in rules:
            al = int(mask.sum())
            hi = int((mask & df.high).sum())
            st = int((mask & df.onset).sum())
            lo = int((mask & ~df.high).sum())
            ppv, ppv_lo, ppv_hi = regional_model.wilson_ci(hi, al)
            sens, sens_lo, sens_hi = regional_model.wilson_ci(hi, n_high)
            ocap, ocap_lo, ocap_hi = regional_model.wilson_ci(st, n_starts)
            rows.append({
                "period": period_label, "nws_rule": rule_name, "weeks": n_weeks,
                "high_weeks": n_high, "starts": n_starts,
                "alert_weeks": al, "starts_captured": st, "high_weeks_alerted": hi,
                "low_mortality_alerts": lo, "ppv": ppv, "ppv_ci_low": ppv_lo, "ppv_ci_high": ppv_hi,
                "high_week_sensitivity": sens, "sens_ci_low": sens_lo, "sens_ci_high": sens_hi,
                "onset_capture": ocap, "onset_ci_low": ocap_lo, "onset_ci_high": ocap_hi,
            })
    return pd.DataFrame(rows)


def outreach_period_metrics(df: pd.DataFrame, label: str) -> list[dict]:
    """Compute rule summaries with Wilson CIs, exact McNemar P, and covered deaths."""
    sm = outreach.summarize(df)
    b, c = sm["nws_only_unique_starts"], sm["nws_plus_mortality_unique_starts"]
    mcnemar_p = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    rows = []
    for rule in outreach.POLICIES:
        sel = df[df[f"{rule}_selected"]]
        slots = int(sm[f"{rule}_slots"])
        starts = int(sm[f"{rule}_starts"])
        cont = int(sm[f"{rule}_continuing_high_weeks"])
        high_tot = starts + cont
        low_w = int(sm[f"{rule}_low_weeks"])
        _, s_lo, s_hi = regional_model.wilson_ci(starts, sm["common_starts"])
        _, p_lo, p_hi = regional_model.wilson_ci(high_tot, slots)
        rows.append({
            "period": label, "rule": rule, "weeks": int(sm["weeks"]),
            "common_starts": int(sm["common_starts"]), "candidate_starts": int(sm["candidate_starts"]),
            "slots": slots, "starts_captured": starts, "continuing_high_weeks": cont,
            "total_high_weeks": high_tot, "low_weeks": low_w,
            "capture_rate": starts / sm["common_starts"], "capture_ci_low": s_lo, "capture_ci_high": s_hi,
            "ppv": high_tot / slots if slots else np.nan, "ppv_ci_low": p_lo, "ppv_ci_high": p_hi,
            "unique_starts": b if rule == "nws_only" else c,
            "shared_starts": int(sm["both_starts"]), "mcnemar_exact_p": mcnemar_p,
            "observed_deaths_covered": int(sel["deaths"].dropna().sum()),
            "deaths_lower_bound": int(sel["deaths"].fillna(1).sum()),
            "deaths_upper_bound": int(sel["deaths"].fillna(9).sum()),
        })
    return rows


def build_cap_sensitivity(cal_panel: pd.DataFrame, full_panel: pd.DataFrame) -> pd.DataFrame:
    """Evaluate seasonal budget caps 1..6 across 2022-2024 and pooled 2022-2025."""
    orig_cap = outreach.CAP
    rows = []
    try:
        for cap in range(1, 7):
            outreach.CAP = cap
            replays = []
            for _, reg_df in cal_panel.groupby("region", sort=True):
                reg_name = reg_df.region.iloc[0]
                for yr in (2022, 2023, 2024, 2025):
                    earlier = reg_df[reg_df.mmwr_year.lt(yr)]
                    season = full_panel[full_panel.region.eq(reg_name) & full_panel.mmwr_year.eq(yr)]
                    replays.append(outreach.replay(season, outreach.calibrate(earlier)))
            all_df = pd.concat(replays, ignore_index=True)
            for period_label, sub in (("2022–2024", all_df[all_df.mmwr_year.le(2024)]),
                                      ("2025_heldout", all_df[all_df.mmwr_year.eq(2025)]),
                                      ("2022–2025", all_df)):
                for item in outreach_period_metrics(sub, period_label):
                    rows.append({"cap_per_region_season": cap} | item)
    finally:
        outreach.CAP = orig_cap
    return pd.DataFrame(rows)


def load_model_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    weights = read_population(POPULATION)
    o24 = read_outcomes(regional_model.MCOD_SOURCE, years=range(2018, 2025), multiple_cause=True)
    o25 = read_2025_mcod(MCOD_2025)
    outcomes = pd.concat([o24, o25], ignore_index=True)

    orig_eval_years = regional_model.EVAL_YEARS
    try:
        regional_model.EVAL_YEARS = EXTENDED_EVAL_YEARS
        f24, f24_hash, _ = regional_model.read_forecast(regional_model.ARCHIVE / "nbm_weeks", weights)
        f25, f25_hash, _ = regional_model.read_forecast(HELD_ARTIFACTS / "nbm_weeks", weights)
        fc = pd.concat([f24, f25], ignore_index=True)[["region", "target_week", "regional_tmax"]].rename(
            columns={"regional_tmax": "forecast_tmax"}
        )
        obs, obs_hash = read_weather(DATA / "noaa", weights, years=EXTENDED_YEARS, day_offsets=range(7))
        obs = aggregate_exposure(obs).rename(columns={"regional_tmax": "target_observed_tmax"})
        pri, pri_hash = read_weather(DATA / "noaa", weights, years=EXTENDED_YEARS)
        pri = aggregate_exposure(pri).rename(columns={"regional_tmax": "prior_tmax"})
        exposures = (
            obs[["region", "target_week", "target_observed_tmax"]]
            .merge(pri[["region", "target_week", "prior_tmax"]], on=["region", "target_week"], validate="one_to_one")
            .merge(fc, on=["region", "target_week"], how="left", validate="one_to_one")
        )
    finally:
        regional_model.EVAL_YEARS = orig_eval_years
    return outcomes, exposures, {"nbm_2025_weeks": f25_hash, "weather_files": obs_hash | pri_hash}


def load_w92() -> pd.DataFrame:
    return pd.concat([
        parse_w92_table(regional_model.W92_SOURCE, "2018; 2019; 2020; 2021; 2022; 2023; 2024"),
        parse_w92_table(W92_2025, "2025 (provisional)"),
    ], ignore_index=True)


def evaluate_regional_models(
    outcomes: pd.DataFrame, exposures: pd.DataFrame, w92: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    orig_eval_years = regional_model.EVAL_YEARS
    try:
        regional_model.EVAL_YEARS = EXTENDED_EVAL_YEARS
        dataset = outcomes.merge(exposures, on=["region", "target_week"], validate="one_to_one")
        ledger_22_25, _, oos_21_25 = regional_model.evaluate(
            dataset, bias_correct=True, normalize_by_threshold=True
        )
        skill_21_25 = compute_2021_2025_skill(exposures)
        model_summary_22_25 = summarize_models_by_period(ledger_22_25)

        w92_bounds = regional_model.w92_exclusion_bounds(
            outcomes[outcomes.region.isin(regional_model.REGIONS)].merge(
                w92, on=["region", "mmwr_year", "mmwr_week"], validate="one_to_one"
            )
        )
        w92_affected = w92_bounds.loc[w92_bounds.w92_status.ne("zero")]
        w92_rows = [
            compare(ledger_22_25).drop(columns="onsets_missed", errors="ignore").assign(scenario="baseline_mcod_2022_2025")
        ]
        for bound in ("lower", "upper"):
            scen = outcomes.merge(
                w92_affected[["region", "mmwr_year", "mmwr_week", f"exclusion_{bound}"]],
                on=["region", "mmwr_year", "mmwr_week"], how="left", validate="one_to_one",
            )
            counts = scen.pop(f"exclusion_{bound}").astype("Int64")
            scen["deaths"] = counts.combine_first(scen.deaths)
            scen.loc[counts.notna(), "status"] = "observed"
            scen_ledger, _, _ = regional_model.evaluate(scen.merge(exposures, on=["region", "target_week"], validate="one_to_one"))
            w92_rows.append(
                compare(scen_ledger).drop(columns="onsets_missed", errors="ignore").assign(
                    scenario=f"w92_excluded_{bound}_2022_2025"
                )
            )
        w92_summary = pd.concat(w92_rows, ignore_index=True)
    finally:
        regional_model.EVAL_YEARS = orig_eval_years
    return ledger_22_25, oos_21_25, model_summary_22_25, skill_21_25, w92_bounds, w92_summary


def summarize_sentinel_states(
    ledger: pd.DataFrame, decisions: pd.DataFrame, states: pd.DataFrame,
) -> pd.DataFrame:
    nbm_all = ledger[ledger.model.eq(outreach.FORECAST)].copy()
    sentinel_rows = []
    for reg, state in SENTINEL_PAIRS:
        merged = nbm_all[nbm_all.region.eq(reg)].merge(
            states[states.state.eq(state)], on=["mmwr_year", "mmwr_week"], how="left", validate="one_to_one"
        )
        both_obs = merged[merged.deaths.notna() & merged.state_deaths.notna()]
        can_correlate = (len(both_obs) >= 3 and both_obs.deaths.nunique() > 1
                         and both_obs.state_deaths.nunique() > 1)
        n_ge10 = int(merged.state_deaths.ge(10).sum())
        n_ge10_high = int((merged.state_deaths.ge(10) & merged.high).sum())
        dec_sub = decisions[decisions.region.eq(reg)].merge(
            states[states.state.eq(state)], on=["mmwr_year", "mmwr_week"], how="left"
        )
        nws_obs_deaths = int(dec_sub.loc[dec_sub.nws_only_selected, "state_deaths"].dropna().sum())
        aug_obs_deaths = int(dec_sub.loc[dec_sub.nws_plus_mortality_selected, "state_deaths"].dropna().sum())
        sentinel_rows.append({
            "region": reg, "sentinel_state": state, "weeks": len(merged),
            "state_observed_ge10_weeks": n_ge10,
            "state_zero_weeks": int(merged.state_deaths.eq(0).sum()),
            "state_suppressed_weeks": int(merged.state_status.eq("suppressed").sum()),
            "state_ge10_and_regional_high": n_ge10_high,
            "regional_high_when_state_suppressed": int((merged.high & merged.state_deaths.isna()).sum()),
            "paired_observed_weeks": len(both_obs),
            "pearson_r": float(both_obs.deaths.corr(both_obs.state_deaths)) if can_correlate else np.nan,
            "spearman_rho": float(both_obs.deaths.corr(both_obs.state_deaths, method="spearman")) if can_correlate else np.nan,
            "state_observed_deaths_total": int(merged.state_deaths.dropna().sum()),
            "nws_only_selected_state_obs_deaths": nws_obs_deaths,
            "nws_plus_mortality_selected_state_obs_deaths": aug_obs_deaths,
        })
    return pd.DataFrame(sentinel_rows)

def main() -> int:
    outcomes, exposures, input_hashes = load_model_inputs()
    ledger_22_25, _, model_summary_22_25, skill_21_25, w92_bounds, w92_summary = evaluate_regional_models(
        outcomes, exposures, load_w92()
    )

    # Build combined 2022-2025 NWS paired & outreach panels
    hist_22_24 = outreach.historical_panel(outreach_calibration.SOURCE)
    nbm_25 = ledger_22_25[ledger_22_25.mmwr_year.eq(2025) & ledger_22_25.model.eq(outreach.FORECAST)].copy()
    panel_25 = load_2025_nws_panel(nbm_25)
    panel_22_25 = pd.concat([hist_22_24, panel_25[hist_22_24.columns]], ignore_index=True)

    severity_reach = build_severity_reach_matrix(panel_22_25)

    cal_21 = pd.read_csv(outreach_calibration.OUTPUT / "calibration_2021.tsv", sep="\t", parse_dates=["target_week"], float_precision="round_trip")
    cal_cols = [
        "region", "mmwr_year", "mmwr_week", "target_week", "forecast_score", "forecast_tmax",
        "scheduled_share", "first_qualifying_cutoff_notice_utc", "severity", "candidate",
    ]
    cal_panel = pd.concat([cal_21[cal_cols], panel_22_25[cal_cols]], ignore_index=True)

    dec_22_24 = pd.read_csv(outreach_calibration.OUTPUT / "decisions.tsv", sep="\t", parse_dates=["target_week"])
    dec_25 = pd.concat([
        outreach.replay(
            panel_25[panel_25.region.eq(reg)],
            outreach.calibrate(cal_panel[cal_panel.region.eq(reg) & cal_panel.mmwr_year.lt(2025)]),
        ).assign(calibration_years="2021,2022,2023,2024")
        for reg in regional_model.REGIONS
    ], ignore_index=True)
    common_cols = [col for col in dec_22_24.columns if col in dec_25.columns]
    dec_22_25 = pd.concat([dec_22_24[common_cols], dec_25[common_cols]], ignore_index=True)

    outreach_rows = []
    for label, sub in (("2022–2024", dec_22_24), ("2025_heldout", dec_25), ("2022–2025", dec_22_25)):
        outreach_rows.extend(outreach_period_metrics(sub, label))
    outreach_summary = pd.DataFrame(outreach_rows)
    cap_sensitivity = build_cap_sensitivity(cal_panel, panel_22_25)

    sentinel_summary = summarize_sentinel_states(ledger_22_25, dec_22_25, read_sentinel_states())

    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "model_ledger_2022_2025.tsv": ledger_22_25,
        "model_summary_2022_2025.tsv": model_summary_22_25,
        "nbm_forecast_skill_2021_2025.tsv": skill_21_25,
        "paired_panel_2022_2025.tsv": panel_22_25,
        "nws_severity_reach_matrix.tsv": severity_reach,
        "outreach_decisions_2022_2025.tsv": dec_22_25,
        "outreach_2022_2025_summary.tsv": outreach_summary,
        "outreach_cap_sensitivity_2022_2025.tsv": cap_sensitivity,
        "w92_2018_2025_audit.tsv": w92_bounds,
        "w92_2018_2025_sensitivity.tsv": w92_summary,
        "sentinel_states_concordance.tsv": sentinel_summary,
    }
    for name, frame in outputs.items():
        frame.to_csv(OUT / name, sep="\t", index=False)

    meta = {
        "extension_script_sha256": sha256(Path(__file__)),
        "mcod_2018_2024_sha256": sha256(regional_model.MCOD_SOURCE),
        "mcod_2025_sha256": sha256(MCOD_2025),
        "w92_2018_2024_sha256": sha256(regional_model.W92_SOURCE),
        "w92_2025_sha256": sha256(W92_2025),
        "sentinel_mcod_sha256": sha256(SENTINEL_MCOD),
        "nws_2025_population_sha256": sha256(HELD_ARTIFACTS / "nws_weekly_population.tsv"),
        "nws_2025_ledger_sha256": sha256(HELD_ARTIFACTS / "nws_weekly_notice_ledger.tsv.gz"),
        **input_hashes,
        "output_sha256": {name: sha256(OUT / name) for name in outputs},
    }
    (OUT / "extension_provenance.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("2022-2025 extension written to", OUT)
    print(model_summary_22_25[model_summary_22_25.period.eq("2022–2025")][
        ["model", "alerts", "onsets_captured", "high_weeks_alerted", "false_alerts", "ppv", "auroc_high_week"]
    ].to_string(index=False))
    return 0


def compute_2021_2025_skill(exposures: pd.DataFrame) -> pd.DataFrame:
    """Compute NBM vs nClimGrid-Daily agreement for 2021-2025 (and 2025 alone)."""
    common = exposures[exposures.region.isin(regional_model.REGIONS)].dropna(
        subset=["forecast_tmax", "target_observed_tmax"]
    ).copy()
    common["year"] = common.target_week.dt.year
    rows = []
    subsets = []
    for reg in regional_model.REGIONS:
        rsub = common[common.region.eq(reg)]
        subsets.extend([
            (reg, "2021-2024", rsub[rsub.year.le(2024)]),
            (reg, "2025", rsub[rsub.year.eq(2025)]),
            (reg, "2021-2025", rsub),
        ])
    for reg, period, sub in subsets:
        diff = sub["forecast_tmax"] - sub["target_observed_tmax"]
        rows.append({
            "region": reg, "period": period, "weeks": len(sub),
            "mean_difference_c": float(diff.mean()),
            "median_difference_c": float(diff.median()),
            "mean_absolute_difference_c": float(diff.abs().mean()),
            "rmse_c": float(np.sqrt(np.mean(diff ** 2))),
            "pearson_r": float(sub["forecast_tmax"].corr(sub["target_observed_tmax"])),
            "spearman_rho": float(sub["forecast_tmax"].corr(sub["target_observed_tmax"], method="spearman")),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raise SystemExit(main())
