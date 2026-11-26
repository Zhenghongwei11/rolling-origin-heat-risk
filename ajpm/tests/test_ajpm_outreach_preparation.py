import unittest

from scripts.pipeline.prepare_ajpm_outreach import decide, target_calendar


class FrozenOutreachPreparationTest(unittest.TestCase):
    def setUp(self):
        policy = {"reach": [.2, .4], "mortality_risk": [5, 10],
                  "cutoff": {"nws_only": None, "nws_plus_mortality": None}}
        self.lock = {"regions": {region: {"policy": policy} for region in ("South", "West")}}
        self.predictions = target_calendar((2026,)).assign(forecast_score=8.0)
        self.nws = self.predictions[["region", "target_week"]].assign(scheduled_share=.3, severity=2)

    def test_complete_calendar_has_decisions_without_outcomes(self):
        decisions, coverage = decide(self.predictions, self.nws, self.lock)
        self.assertEqual(coverage.common_input_weeks.tolist(), [22, 22])
        self.assertEqual(len(decisions), 44)
        self.assertFalse({"deaths", "high", "onset"} & set(decisions))
        self.assertEqual(decisions.groupby("region").nws_only_selected.sum().tolist(), [3, 3])

    def test_missing_warning_week_is_not_a_zero_coverage_week(self):
        decisions, coverage = decide(self.predictions, self.nws.iloc[1:], self.lock)
        self.assertEqual(coverage.common_input_weeks.tolist(), [21, 22])
        self.assertEqual(set(decisions.region), {"West"})

    def test_rejects_outcomes_in_prediction_inputs(self):
        with self.assertRaisesRegex(ValueError, "only decision inputs"):
            decide(self.predictions.assign(deaths=0), self.nws, self.lock)
