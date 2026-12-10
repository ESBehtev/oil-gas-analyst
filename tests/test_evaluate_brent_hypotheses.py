from datetime import date
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.evaluate_brent_hypotheses import evaluate


class BrentHypothesesTests(unittest.TestCase):
    def test_issue_month_price_is_excluded_even_if_in_workbook(self):
        december = date(2025, 12, 1)
        january = date(2026, 1, 1)
        february = date(2026, 2, 1)
        march = date(2026, 3, 1)
        cases = [
            {"issue_month": issue.isoformat(), "release_date": issue.replace(day=10).isoformat(),
             "target_month": target.isoformat(), "horizon_months": 2,
             "source": issue.isoformat() + ".xlsx", "vintage_naive": 65, "steo": 70}
            for issue, target in ((december, january), (january, february), (february, march))
        ]
        books = [
            (december, date(2025, 11, 1), {}, {january: 1}),
            (january, december, {}, {february: 2}),
            (february, february, {january: 69, february: 999}, {march: 3}),
        ]
        with patch("scripts.evaluate_brent_hypotheses.read_vintage", side_effect=books), \
             patch("scripts.evaluate_brent_hypotheses.MIN_TRAIN", 1), \
             patch("scripts.evaluate_brent_hypotheses.predict_adjustment", return_value=2) as fit:
            result = evaluate(cases, Path("."), [])
        fit.assert_called_once_with([({"inventories": 1}, 4)], ("inventories",), [3])
        self.assertEqual(result[-1]["forecasts"]["inventories"], 67)
