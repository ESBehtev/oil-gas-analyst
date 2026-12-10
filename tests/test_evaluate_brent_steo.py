from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from analyst.forecast import shift_month
from scripts.evaluate_brent_steo import evaluate


class BrentSteoTests(unittest.TestCase):
    def test_strict_history_is_independent_of_reference_and_common_releases(self):
        first = date(2024, 1, 1)
        second = shift_month(first, 1)
        months = [shift_month(first, i) for i in range(-8, 3)]

        def vintage(issue):
            index = months.index(issue)
            prices = {month: 50 + i for i, month in enumerate(months)}
            prices[months[index - 5]] = 900
            del prices[months[index - 4]]
            prices[shift_month(issue, 2)] = 80
            return issue, shift_month(issue, -1), prices

        releases = {
            "https://www.eia.gov/outlooks/steo/archives/jan24.pdf": date(2024, 1, 9),
            "https://www.eia.gov/outlooks/steo/archives/feb24.pdf": date(2024, 2, 6),
        }
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "brent.csv"
            dataset.write_text("observation_date,MCOILBRENTEU\n" + "".join(
                f"{month},200\n" for month in months
            ))
            with patch("scripts.evaluate_brent_steo.read_vintage", side_effect=[vintage(first), vintage(second)]), \
                 patch("scripts.evaluate_brent_steo.backtest", return_value=(["naive"] * 3, [], {})):
                result = evaluate([Path("jan.xlsx"), Path("feb.xlsx")], dataset, release_dates=releases)

        self.assertEqual(result["common_releases"], ["2024-01-01"])
        self.assertEqual([item["matched"] for item in result["common_release_metrics_usd_per_bbl"].values()],
                         [1, 1, 1])
        case = result["cases"][0]
        self.assertEqual(case["vintage_history_months"], 3)
        self.assertEqual(case["vintage_naive"], 57)
        self.assertEqual(case["actual"], 200)
        self.assertEqual(case["evaluation_type"], "release_month_nowcast")
