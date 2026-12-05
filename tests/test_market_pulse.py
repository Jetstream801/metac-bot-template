import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import market_pulse as mp

NOW = datetime(2026, 12, 4, 21, 0, tzinfo=timezone.utc)
CLOSE = datetime(2026, 12, 7, 4, 0, tzinfo=timezone.utc)


def q(qid, close=CLOSE):
    return SimpleNamespace(id_of_question=qid, close_time=close)


class DueTest(unittest.TestCase):
    def test_never_forecast_is_due(self):
        self.assertEqual([x.id_of_question for x in mp.due([q(1)], {}, NOW)], [1])

    def test_forecast_earlier_not_due_before_final_window(self):
        done = {"1": (NOW - timedelta(hours=1)).isoformat()}
        self.assertEqual(mp.due([q(1)], done, NOW), [])

    def test_refreshed_once_inside_final_window(self):
        inside = CLOSE - timedelta(hours=mp.FINAL_HOURS - 1)
        done = {"1": (NOW - timedelta(hours=1)).isoformat()}
        self.assertEqual(len(mp.due([q(1)], done, inside)), 1)
        mp.mark(done, [1], inside)
        later = inside + timedelta(hours=10)
        self.assertEqual(mp.due([q(1)], done, later), [])

    def test_closed_or_missing_close_skipped(self):
        self.assertEqual(mp.due([q(1, NOW - timedelta(minutes=1)), q(2, None)], {}, NOW), [])

    def test_naive_close_time_treated_as_utc_and_sorted(self):
        naive = CLOSE.replace(tzinfo=None)
        out = mp.due([q(2, naive + timedelta(days=14)), q(1, naive)], {}, NOW)
        self.assertEqual([x.id_of_question for x in out], [1, 2])

    def test_mark_prunes_old_records(self):
        done = {"9": (NOW - timedelta(days=mp.KEEP_DAYS + 1)).isoformat()}
        mp.mark(done, [1], NOW)
        self.assertEqual(sorted(done), ["1"])


if __name__ == "__main__":
    unittest.main()


class DeferralTest(unittest.TestCase):
    def test_only_pure_run_limit_errors_are_deferrals(self):
        import budget
        lim = RuntimeError("Run spending limit reached ($1.14 of $1.00); skipping this question until a later run.")
        self.assertTrue(budget.is_deferral(lim))
        self.assertTrue(budget.is_deferral(ExceptionGroup("Error while processing question", [ExceptionGroup("All 1 failed", [lim])])))
        self.assertFalse(budget.is_deferral(ExceptionGroup("x", [lim, ValueError("bad json")])))
        self.assertFalse(budget.is_deferral(ValueError("bad json")))
        self.assertFalse(budget.is_deferral(object()))
