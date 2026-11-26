import unittest

import numpy as np
import pandas as pd

from scripts.pipeline.stage_ajpm_outreach import CAP, POLICIES, calibrate, qualify_weeks, replay, summarize


def weeks(share, risk, high=None):
    count = len(share)
    return qualify_weeks(pd.DataFrame({
        "region": ["South"] * count,
        "mmwr_year": [2026] * count,
        "target_week": pd.date_range("2026-05-03", periods=count, freq="7D"),
        "scheduled_share": share,
        "forecast_score": risk,
        "severity": [1] * count,
        "high": pd.array(high if high is not None else [False] * count, dtype="boolean"),
    }))


class OutreachReplayTest(unittest.TestCase):
    def test_chronology_and_cap(self):
        reference = calibrate(weeks([.1, .2, .3, .4, .5], [1, 2, 3, 4, 5]))
        future = weeks([.6, .7, .8, .9, 1], [6, 7, 8, 9, 10])
        all_weeks = replay(future.iloc[::-1], reference)
        prefix = replay(future.iloc[:3], reference)
        pd.testing.assert_frame_equal(prefix, all_weeks.iloc[:3])
        for name in POLICIES:
            self.assertEqual(all_weeks[f"{name}_selected"].sum(), CAP)
            self.assertEqual(all_weeks[f"{name}_budget_exhausted"].tolist(), [False, False, False, True, True])

    def test_threshold_ties_and_common_candidate_gate(self):
        reference = calibrate(weeks([.4] * 5, [4] * 5))
        future = weeks([.4, .9, 0, np.nan, .7], [4, np.nan, 9, 9, 9])
        result = replay(future, reference)
        self.assertEqual(result.candidate.tolist(), [True, False, False, False, True])
        self.assertEqual(result.common_inputs.tolist(), [True, False, True, False, True])
        for name in POLICIES:
            self.assertEqual(result[f"{name}_selected"].tolist(), [False, False, False, False, True])

    def test_unknown_episode_start_and_no_future_labels_used(self):
        reference = calibrate(weeks([.1, .2], [1, 2]))
        frame = weeks([.2] * 5, [2] * 5, high=[True, pd.NA, True, False, True])
        expected = pd.Series([pd.NA, False, pd.NA, False, True], dtype="boolean", name="onset")
        pd.testing.assert_series_equal(frame.onset, expected)
        changed = weeks([.2] * 5, [2] * 5, high=[False] * 5)
        selection_fields = [f"{name}_selected" for name in POLICIES]
        result = replay(frame, reference)
        pd.testing.assert_frame_equal(result[selection_fields], replay(changed, reference)[selection_fields])
        self.assertEqual(summarize(result)["unknown_onset_weeks"], 2)

    def test_warning_precedence_within_each_rule(self):
        reference = calibrate(weeks([.1, .2, .3, .4, .5], [1, 2, 3, 4, 5]))
        future = weeks([.99, .01], [99, .1])
        future.loc[1, "severity"] = 2
        result = replay(future, reference)
        for name in POLICIES:
            self.assertGreater(result[f"{name}_score"].iloc[1], result[f"{name}_score"].iloc[0])
