"""Compare three weekly outreach rules using the same archived alerts and forecasts."""

from itertools import combinations

import numpy as np
import pandas as pd

from . import outreach
from .weekly_inputs import HEAT_SEASON, mmwr_start

KEYS = ["region", "mmwr_year", "mmwr_week", "target_week"]
CAPS = (3, 2)
YEARS = range(2022, 2026)
POLICIES = ("nws_only", "nws_plus_temperature", "nws_plus_mortality")


def calendar(years):
    return pd.DataFrame(
        [(region, year, week, mmwr_start(year, week))
         for region in outreach.REGIONS for year in years for week in HEAT_SEASON],
        columns=KEYS,
    )


def temperature_anomalies(calibration, panel, exposures):
    """Estimate each week's temperature reference from complete, eligible prior seasons."""
    seasons = pd.concat([calibration, panel], ignore_index=True)
    seasons = calendar(range(2021, 2026)).merge(
        seasons, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not seasons.pop("_merge").eq("both").all() or not panel.common_inputs.all():
        raise ValueError("Incomplete forecast or alert calendar.")
    seasons["decision_utc"] = seasons.target_week.dt.tz_localize("UTC") - pd.Timedelta(hours=3)
    candidates = seasons.loc[seasons.candidate]
    notices = pd.to_datetime(candidates.first_qualifying_cutoff_notice_utc, utc=True, format="mixed")
    if (not seasons.candidate.eq(seasons.scheduled_share.gt(0)).all()
            or not notices.le(candidates.decision_utc).all()):
        raise ValueError("Alert eligibility or notice time conflicts with the decision cutoff.")

    observed = calendar(range(2018, 2024)).merge(
        exposures[["region", "target_week", "target_observed_tmax"]],
        on=outreach.KEYS, how="left", validate="one_to_one")
    if not np.isfinite(observed.target_observed_tmax).all():
        raise ValueError("Missing weekly temperatures in the historical reference.")
    available = observed.target_week + pd.Timedelta(days=7) + pd.DateOffset(months=9)
    season_release = available.groupby(observed.mmwr_year).transform("max")
    pieces = []
    for year, season in seasons.groupby("mmwr_year"):
        history = observed.loc[season_release.le(season.decision_utc.min().tz_localize(None))]
        training_years = sorted(history.mmwr_year.unique())
        if training_years != list(range(2018, year - 1)):
            raise ValueError(f"Unexpected reference years for {year}.")
        keys = ["region", "mmwr_week"]
        means = history.groupby(keys, as_index=False).target_observed_tmax.mean()
        joined = season.merge(means.rename(columns={"target_observed_tmax": "climatology_tmax"}),
                              on=keys, how="left", validate="one_to_one")
        pieces.append(joined.assign(
            climate_training_years=",".join(map(str, training_years)),
            forecast_anomaly=joined.forecast_tmax - joined.climatology_tmax,
        ))
    combined = pd.concat(pieces, ignore_index=True)
    if not np.isfinite(combined.forecast_anomaly).all():
        raise ValueError("Missing forecast temperature anomaly.")
    return combined


def policy_scores(frame, reference):
    existing = outreach.policy_scores(frame, reference)
    reach = outreach.midrank(reference["reach"], frame.scheduled_share)
    temperature = outreach.midrank(reference["temperature"], frame.forecast_anomaly)
    existing["nws_plus_temperature"] = 2 * frame.severity + (reach + temperature) / 2
    return existing


def replay(frame, cap):
    decisions = []
    for (region, year), season in frame.loc[frame.mmwr_year.isin(YEARS)].groupby(["region", "mmwr_year"]):
        history = frame.loc[frame.region.eq(region) & frame.mmwr_year.lt(year)]
        candidates = history.loc[history.candidate]
        if candidates.empty:
            raise ValueError(f"Missing calibration candidates for {region} {year}.")
        years = sorted(history.mmwr_year.unique())
        reference = {"reach": sorted(candidates.scheduled_share), "temperature": sorted(candidates.forecast_anomaly),
                     "mortality_risk": sorted(candidates.forecast_score)}
        historical_scores = policy_scores(candidates, reference)
        quota = cap * len(years)
        season = season.sort_values("target_week").copy()
        scores = policy_scores(season, reference).where(season.candidate, axis=0)
        for policy in POLICIES:
            cutoff = float(np.sort(historical_scores[policy])[-quota - 1]) if len(candidates) > quota else None
            score = scores[policy]
            below = season.candidate & score.lt(cutoff) if cutoff is not None else pd.Series(False, index=season.index)
            tie = season.candidate & score.eq(cutoff) if cutoff is not None else pd.Series(False, index=season.index)
            passes = season.candidate & ~(below | tie)
            used_before = (passes.cumsum() - passes.astype(int)).clip(upper=cap)
            exhausted = used_before.eq(cap)
            selected = passes & ~exhausted
            no_alert = season.nws_available & season.scheduled_share.eq(0)
            reason = np.select(
                [flag.to_numpy(dtype=bool) for flag in
                 (season.common_inputs.eq(False), no_alert, below, tie, exhausted, selected)],
                ["missing_input", "no_alert_at_cutoff", "below_cutoff", "at_cutoff", "cap_exhausted", "selected"],
                default="unclassified",
            )
            decisions.append(season.assign(
                cap=cap, rule=policy, calibration_years=",".join(map(str, years)),
                calibration_candidates=len(candidates), score=score, cutoff=cutoff,
                below_cutoff=below, tie_at_cutoff=tie, slots_before=used_before,
                budget_exhausted=exhausted, selected=selected, no_alert_at_cutoff=no_alert,
                decision_reason=reason,
            ))
    return pd.concat(decisions, ignore_index=True)


def summarize(decisions):
    rules, pairs = [], []
    for cap, all_weeks in decisions.groupby("cap", sort=False):
        groups = [(region, str(year), rows) for (region, year), rows
                  in all_weeks.groupby(["region", "mmwr_year"])]
        groups.extend((region, "2022–2025", rows) for region, rows in all_weeks.groupby("region"))
        groups.extend(("Both", str(year), rows) for year, rows in all_weeks.groupby("mmwr_year"))
        groups.extend([("Both", "2022–2024", all_weeks.loc[all_weeks.mmwr_year.lt(2025)]),
                       ("Both", "2022–2025", all_weeks)])
        for region, period, rows in groups:
            ids = {"cap": cap, "region": region, "period": period}
            weekly = rows.drop_duplicates(KEYS).set_index(KEYS)
            selected = rows.pivot(index=KEYS, columns="rule", values="selected").reindex(weekly.index)
            onset = weekly.onset.fillna(False)
            high = weekly.high.fillna(False)
            counts = {"weeks": len(weekly), "all_starts": int(onset.sum()),
                      "candidate_starts": int((onset & weekly.candidate).sum())}
            for rule in POLICIES:
                taken = selected[rule]
                captured = int((taken & onset).sum())
                rules.append(ids | counts | {
                    "rule": rule, "slots": int(taken.sum()), "starts_captured": captured,
                    "candidate_start_capture": captured / counts["candidate_starts"] if counts["candidate_starts"] else np.nan,
                    "all_start_capture": captured / counts["all_starts"] if counts["all_starts"] else np.nan,
                    "continuing_high_weeks": int((taken & high & weekly.onset.eq(False).fillna(False)).sum()),
                    "low_weeks": int((taken & weekly.high.eq(False).fillna(False)).sum()),
                    "unknown_outcome_weeks": int((taken & (weekly.high.isna() | (high & weekly.onset.isna()))).sum()),
                })
            for base, added in combinations(POLICIES, 2):
                lhs, rhs = selected[base], selected[added]
                shared = lhs & rhs
                base_only, added_only = lhs & ~rhs, rhs & ~lhs
                slot_delta = (rhs.astype(int) - lhs.astype(int)).groupby(level=["region", "mmwr_year"]).sum()
                pairs.append(ids | counts | {
                    "baseline": base, "comparison": added,
                    "baseline_slots": int(lhs.sum()), "comparison_slots": int(rhs.sum()),
                    "slot_difference": int(slot_delta.sum()),
                    "same_slots_in_every_region_season": bool(slot_delta.eq(0).all()),
                    "region_seasons_using_more_slots": int(slot_delta.gt(0).sum()),
                    "region_seasons_using_fewer_slots": int(slot_delta.lt(0).sum()),
                    "shared_weeks": int(shared.sum()), "baseline_only_weeks": int(base_only.sum()),
                    "comparison_only_weeks": int(added_only.sum()), "shared_starts": int((shared & onset).sum()),
                    "baseline_only_starts": int((base_only & onset).sum()),
                    "comparison_only_starts": int((added_only & onset).sum()),
                    "net_starts": int((added_only & onset).sum() - (base_only & onset).sum()),
                })
    return pd.DataFrame(rules), pd.DataFrame(pairs)


def verify_decisions(decisions, summary, archived, archived_caps):
    cap3 = decisions.loc[decisions.cap.eq(3)]
    for rule in outreach.POLICIES:
        aligned = cap3.loc[cap3.rule.eq(rule)].merge(archived, on=KEYS, validate="one_to_one")
        for col in ("selected", "slots_before", "budget_exhausted"):
            if len(aligned) != len(archived) or not aligned[col].eq(aligned[f"{rule}_{col}"]).all():
                raise ValueError(f"Original cap-three decisions changed for {rule}: {col}")
    archived_caps = archived_caps.loc[archived_caps.cap_per_region_season.isin(CAPS)].rename(
        columns={"cap_per_region_season": "cap"})
    archived_caps["period"] = archived_caps.period.replace({"2025_heldout": "2025"})
    aligned = summary.loc[summary.region.eq("Both")].merge(
        archived_caps, on=["cap", "period", "rule"], validate="one_to_one", suffixes=("", "_archived"))
    for col in ("weeks", "candidate_starts", "slots", "starts_captured", "continuing_high_weeks", "low_weeks"):
        if len(aligned) != len(archived_caps) or not aligned[col].eq(aligned[f"{col}_archived"]).all():
            raise ValueError(f"Original cap summary differs on {col}.")
    if (decisions.decision_reason.eq("unclassified").any()
            or not decisions.selected.eq(decisions.decision_reason.eq("selected")).all()
            or (decisions.selected & (~decisions.candidate | decisions.tie_at_cutoff
                                      | decisions.below_cutoff | decisions.budget_exhausted)).any()):
        raise ValueError("A decision violates eligibility, cutoff, or cap.")
    selected_per_group = decisions.groupby(["cap", "rule", "region", "mmwr_year"]).selected.sum()
    if (selected_per_group > selected_per_group.index.get_level_values("cap")).any():
        raise ValueError("A region-season exceeds its cap.")
    if not summary.slots.eq(summary[["starts_captured", "continuing_high_weeks", "low_weeks",
                                    "unknown_outcome_weeks"]].sum(axis=1)).all():
        raise ValueError("Selected-week outcome classes do not add up.")


def compare(calibration, panel, exposures, original_decisions, cap_sensitivity):
    frame = temperature_anomalies(calibration, panel, exposures)
    decisions = pd.concat([replay(frame, cap) for cap in CAPS], ignore_index=True)
    summary, pairs = summarize(decisions)
    verify_decisions(decisions, summary, original_decisions, cap_sensitivity)
    misses = decisions.loc[decisions.onset.fillna(False) & ~decisions.selected]
    return {
        "outreach_rule_decisions.tsv": decisions,
        "outreach_rule_summary.tsv": summary,
        "outreach_rule_pairs.tsv": pairs,
        "outreach_missed_starts.tsv": misses,
    }
