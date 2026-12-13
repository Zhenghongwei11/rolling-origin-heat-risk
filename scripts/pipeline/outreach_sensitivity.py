"""Evaluate seasonal capacity, inclusive cutoffs and alternative calibration targets."""

from itertools import combinations
from math import comb

import pandas as pd

from .outreach_comparison import POLICIES as RULES, temperature_anomalies

REGIONS = ("South", "West")
WEEKS = range(18, 40)


def prepare(frame):
    features, high, onset = {}, set(), set()
    for row in frame.itertuples(index=False):
        k = row.region, row.mmwr_year, row.mmwr_week
        if row.mmwr_year >= 2022:
            if row.high:
                high.add(k)
            if row.onset:
                onset.add(k)
        if row.candidate:
            features[k] = (row.severity, row.scheduled_share, row.forecast_anomaly,
                           row.forecast_score)
    return features, high, onset


def scores(v, history):
    # All scores are scaled by 4N. Integer comparisons preserve exact midrank ties.
    reach, temp, mortality = [sum((h[i] < v[i]) + (h[i] <= v[i]) for h in history)
                              for i in (1, 2, 3)]
    base = 8 * len(history) * v[0]
    return (base + 2 * reach, base + reach + temp, base + reach + mortality)


def evaluate(features, high, onset, cap, target, inclusive):
    for region in REGIONS:
        for year in range(2022, 2026):
            history = [v for (r, y, _), v in features.items() if r == region and y < year]
            n = len(history)
            quota = target * (year - 2021)
            if quota >= n:
                raise ValueError("Calibration sample too small")
            # Same (quota + 1)-th largest order statistic for strict and inclusive runs.
            cutoffs = [sorted(col, reverse=True)[quota]
                       for col in zip(*(scores(v, history) for v in history))]
            used = [0] * len(RULES)
            for week in WEEKS:
                k = region, year, week
                raw = scores(features[k], history) if k in features else [None] * 3
                for j, rule in enumerate(RULES):
                    s, cutoff = raw[j], cutoffs[j]
                    passes = s is not None and (s > cutoff or (inclusive and s == cutoff))
                    selected = passes and used[j] < cap
                    yield dict(cap=cap, target=target, inclusive=inclusive, rule=rule,
                               region=region, year=year, week=week, candidate=k in features,
                               score=s/(4*n) if s is not None else None, cutoff=cutoff/(4*n),
                               tie=s == cutoff, passes=passes, slots_before=used[j],
                               full=used[j] == cap, selected=selected, high=k in high, onset=k in onset)
                    used[j] += selected


def exact_p(a, b):
    x, y = len(a - b), len(b - a)
    return min(1.0, 2 * sum(comb(x+y, i) for i in range(min(x,y)+1)) / 2**(x+y))


def sensitivity(calibration, panel, exposures, reference_decisions):
    """Use prior seasons for calibration and a common Saturday cutoff across rules."""
    inputs = prepare(temperature_anomalies(calibration, panel, exposures))
    reference = {(row.cap, row.rule, row.region, row.mmwr_year, row.mmwr_week): row.selected
                 for row in reference_decisions.itertuples(index=False)}
    decisions, totals, tests, checked = [], [], [], {}
    scenarios = [(c,c,False) for c in range(1,7)] + [(c,c,True) for c in (2,3,6)]
    scenarios += [(3,4,False), (3,5,False)]
    for cap, target, inclusive in scenarios:
        rows = list(evaluate(*inputs, cap, target, inclusive))
        decisions.extend(rows)
        if cap == target and cap in (2,3) and not inclusive:
            for d in rows:
                checked[cap,d["rule"],d["region"],d["year"],d["week"]] = d["selected"]
        scenario = dict(cap=cap, target=target, inclusive=inclusive)
        for area in ("Both", *REGIONS):
            starts = {}
            for rule in RULES:
                selected = [d for d in rows if d["selected"] and d["rule"] == rule
                            and area in ("Both", d["region"])]
                starts[rule] = {(d["region"],d["year"],d["week"]) for d in selected if d["onset"]}
                hits = sum(d["high"] for d in selected)
                totals.append(dict(**scenario, region=area, rule=rule, selected=len(selected),
                                   starts=len(starts[rule]), high=hits, lower=len(selected)-hits,
                                   ppv_pct=round(100*hits/len(selected),1) if selected else ""))
            for a,b in combinations(RULES,2):
                tests.append(dict(**scenario, region=area, first=a, second=b,
                                  first_only=len(starts[a]-starts[b]), second_only=len(starts[b]-starts[a]),
                                  exact_p=exact_p(starts[a],starts[b])))
    if checked != reference:
        raise ValueError("Primary and secondary selections differ across analyses")
    return {
        "threshold_decisions.tsv": pd.DataFrame(decisions),
        "threshold_summary.tsv": pd.DataFrame(totals),
        "threshold_pairs.tsv": pd.DataFrame(tests),
    }
