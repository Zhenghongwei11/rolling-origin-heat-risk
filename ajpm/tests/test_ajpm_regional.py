import unittest

import pandas as pd

from scripts.pipeline.ajpm_weekly_input import mmwr_start
from scripts.pipeline.stage_ajpm_regional import aggregate_exposure, classify, cutoff_bounds, model_scores


class RegionalFeasibilityTests(unittest.TestCase):
    def test_suppressed_tail_can_leave_cutoff_unidentified(self):
        frame = pd.DataFrame({"deaths": pd.Series([pd.NA] * 10, dtype="Int64"),
                              "status": ["suppressed"] * 10})
        self.assertEqual(cutoff_bounds(frame), (1, 9))
        frame.loc[9, ["deaths", "status"]] = [13, "observed"]
        self.assertEqual(cutoff_bounds(frame), (13, 13))

    def test_missing_week_does_not_create_known_episode_start(self):
        frame = pd.DataFrame({
            "mmwr_year": [2025] * 5, "mmwr_week": list(range(18, 23)),
            "target_week": pd.date_range("2025-04-27", periods=5, freq="7D"),
            "deaths": pd.Series([20, pd.NA, 20, pd.NA, 20], dtype="Int64"),
            "status": ["observed", "suppressed", "observed", "missing", "observed"],
        })
        self.assertEqual(classify(frame, 13).onset.tolist(), [False, False, True, False, False])

    def test_national_and_regional_averages_share_weights(self):
        frame = pd.DataFrame({"region": ["South", "South", "West"],
                              "target_week": [pd.Timestamp("2025-04-27")] * 3,
                              "tmax": [10., 30., 35.], "population": [1, 3, 4]})
        pooled = aggregate_exposure(frame).set_index("region")
        self.assertEqual(pooled.regional_tmax.to_dict(), {"South": 25., "West": 35.})
        self.assertEqual(pooled.conus_tmax.tolist(), [30., 30.])

    def test_alert_cutoffs_can_be_calibrated_without_early_event_labels(self):
        rows = [(year, week, mmwr_start(year, week), pd.NA if week != 24 else 15,
                 "suppressed" if week != 24 else "observed", float(week + year % 2), float(week))
                for year in (2018, 2019, 2021) for week in range(18, 40)]
        frame = pd.DataFrame(rows, columns=["mmwr_year", "mmwr_week", "target_week", "deaths",
                                            "status", "regional_tmax", "conus_tmax"])
        scores = model_scores(frame, 2021)
        self.assertEqual(len(scores), 66)
        self.assertTrue(scores.high.isna().all())
        self.assertTrue(scores.score.gt(0).all())


if __name__ == "__main__":
    unittest.main()
