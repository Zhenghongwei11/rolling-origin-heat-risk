"""Calibration and scoring for standalone mortality forecast alerts."""

import numpy as np
import pandas as pd

CAP = 3
WEEKS = 22


def label_and_alert(scores: pd.DataFrame, cutoffs: dict[str, float]) -> pd.DataFrame:
    pieces = []
    for (_, model), frame in scores.groupby(["year", "model"], sort=False):
        frame = frame.sort_values("target_week").copy()
        preceding_low = ~frame.high.shift(fill_value=True) & frame.week.diff().eq(1)
        frame["onset"] = frame.high & preceding_low
        frame["cutoff"] = cutoffs[model]
        eligible = frame.score.ge(cutoffs[model])
        frame["alert"] = eligible & eligible.cumsum().le(CAP)
        pieces.append(frame)
    return pd.concat(pieces, ignore_index=True)


def training_cutoffs(scores: pd.DataFrame) -> dict[str, float]:
    cutoffs = {}
    for model, frame in scores.groupby("model"):
        values = np.sort(frame.score.to_numpy())
        max_alerts = (CAP * len(values)) // WEEKS
        cutoffs[model] = float(np.nextafter(values[-(max_alerts + 1)], np.inf))
    return cutoffs


def compare(ledger: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, p in ledger.groupby("model"):
        rows.append({
            "model": model, "weeks": len(p), "high_weeks": int(p.high.sum()),
            "episodes_with_known_onset": int(p.onset.sum()), "alerts": int(p.alert.sum()),
            "onsets_captured": int((p.onset & p.alert).sum()),
            "high_weeks_alerted": int((p.high & p.alert).sum()),
            "other_high_week_alerts": int((p.high & ~p.onset & p.alert).sum()),
            "false_alerts": int((~p.high & p.alert).sum()),
        })
    return pd.DataFrame(rows)
