import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.pipeline.ajpm_weekly_input import mmwr_start, read_wonder_weekly
from scripts.pipeline.stage_ajpm_weekly import (
    ALERT_BUDGET, ARCHIVED, OBSERVED, alert_threshold, backtest, join_archived_weather, summarize,
)
from scripts.pipeline.validate_ajpm_2025 import label_and_alert

FOOTER = (
    '"Group By: MMWR Year; MMWR Week"\n'
    '"UCD - ICD-10 Codes: X30 (Exposure to excessive natural heat)"\n'
    '"Ten-Year Age Groups: 65-74 years; 75-84 years; 85+ years"\n'
)


class WeeklyIntakeTests(unittest.TestCase):
    def test_native_week_censorship_and_unknown_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "export.tsv"
            path.write_text(
                "Notes\tMMWR Week\tMMWR Week Code\tDeaths\n"
                "\t2018 Week 18\t2018/18\t11\n"
                "\t2018 Week 19\t2018/19\tSuppressed\n"
                "\t2018 Week Not Available\t2018/99\t0\n" + FOOTER,
                encoding="utf-8",
            )
            table = read_wonder_weekly(path, 2018, 2018)
            self.assertEqual(len(table), 22)
            self.assertEqual(list(table.status[:3]), ["observed", "suppressed", "missing"])
            self.assertEqual(table.deaths.iloc[0], 11)
            self.assertTrue(table.deaths.iloc[1:].isna().all())
            self.assertEqual(table.target_week.iloc[0], pd.Timestamp("2018-04-29"))
            raw = path.read_text()
            path.write_text(raw.replace("2018/18\t11", "2018/18\t1.5"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Noninteger"):
                read_wonder_weekly(path, 2018, 2018)
            path.write_text(raw.replace("MMWR Week\tMMWR Week Code", "Month\tMonth Code"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "native MMWR Week"):
                read_wonder_weekly(path, 2018, 2018)

    def test_mmwr_week_one_may_start_in_prior_year(self):
        self.assertEqual(mmwr_start(2020, 1), pd.Timestamp("2019-12-29"))


class WeeklyEvaluationTests(unittest.TestCase):
    def test_locked_rule_uses_first_three_alerts_and_only_known_onsets(self):
        frame = pd.DataFrame({
            "year": [2025] * 5, "week": [18, 19, 20, 21, 22],
            "target_week": pd.date_range("2025-04-27", periods=5, freq="7D"),
            "model": ["example"] * 5, "score": [1., 2., 1., 2., 30.],
            "high": [True, False, True, True, False],
        })
        out = label_and_alert(frame, {"example": 1.0})
        self.assertEqual(out.alert.tolist(), [True, True, True, False, False])
        self.assertEqual(out.onset.tolist(), [False, False, True, False, False])

    def test_training_availability_and_suppression(self):
        rows = []
        for year in (2018, 2019, 2020):
            for week in range(18, 40):
                date = mmwr_start(year, week).tz_localize("UTC")
                # The artificially delayed observations must be removed from all 2020 fits.
                eligible = pd.Timestamp("2022-01-01", tz="UTC") if week == 18 else date
                suppressed = week == 19
                rows.append({
                    "mmwr_year": year, "mmwr_week": week, "target_week": date,
                    "issue_at_utc": date, "label_eligible_at_utc": eligible,
                    "horizon_weeks": 1, "deaths": np.nan if suppressed else week,
                    "status": "suppressed" if suppressed else "observed", OBSERVED: float(week),
                })
        ledger = pd.DataFrame(backtest(pd.DataFrame(rows), "observed", [OBSERVED], 2020))
        self.assertEqual(set(ledger.mmwr_year), {2020})
        self.assertEqual(set(ledger.training_weeks), {42})
        self.assertTrue(ledger.latest_training_eligibility.le(ledger.issue_at_utc).all())
        self.assertTrue(ledger.latest_training_target.lt(ledger.target_week).all())
        suppressed = ledger[ledger.outcome_status.eq("suppressed")]
        self.assertEqual(len(suppressed), 3)
        self.assertTrue(suppressed.observed_deaths.isna().all())
        self.assertTrue(suppressed.event.eq(0).all())
        self.assertTrue(ledger.training_alert_fraction.le(ALERT_BUDGET).all())
        seasonal = summarize(ledger).query("model == 'seasonal'").iloc[0]
        self.assertEqual(seasonal.weeks, 22)
        self.assertEqual(seasonal.exact_mae_weeks, 21)

    def test_as_issued_forecasts_do_not_use_updates_from_future(self):
        target = pd.Timestamp("2020-05-03")
        frame = pd.DataFrame({"target_week": [target], "issue_at_utc": [pd.Timestamp("2020-05-03T12:00Z")]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weather.csv"
            path.write_text(
                f"target_week,issued_at_utc,{ARCHIVED}\n"
                "2020-05-03,2020-05-03T10:00Z,70\n"
                "2020-05-03,2020-05-03T13:00Z,99\n",
                encoding="utf-8",
            )
            output = join_archived_weather(frame, path)
            self.assertEqual(output[ARCHIVED].tolist(), [70])

    def test_budget_without_splitting_ties(self):
        scores = np.array([1] * 80 + [2] * 20)
        self.assertTrue(np.mean(scores >= alert_threshold(scores)) <= ALERT_BUDGET)


if __name__ == "__main__":
    unittest.main()
