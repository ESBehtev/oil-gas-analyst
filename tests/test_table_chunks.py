import unittest

from scripts.evaluate_table_chunks import table_chunks


class TableChunksTests(unittest.TestCase):
    def test_binds_years_and_units_to_each_row(self):
        record = {"id": "test", "locator": "report.pdf#page=3", "page": 3}
        text = """
        U.S. energy market indicators 2023 2024 2025
        Natural gas price at Henry Hub (dollars per million British
        thermal units)
        $2.50 $2.20 $2.90
        Shares of U.S. electricity generation
        Coal 17% 15% 14%
        U.S. CO2 emissions (billion metric tons) 4.8 4.8 4.7
        Data source: U.S. Energy Information Administration
        """
        rows = table_chunks(text, record)
        self.assertEqual([row["text"] for row in rows], [
            "Natural gas price at Henry Hub (dollars per million British thermal units). "
            "2023: $2.50; 2024: $2.20; 2025: $2.90.",
            "Share of U.S. electricity generation from Coal (percent). 2023: 17%; 2024: 15%; 2025: 14%.",
            "U.S. CO2 emissions (billion metric tons). 2023: 4.8; 2024: 4.8; 2025: 4.7.",
        ])
        self.assertTrue(all(row["locator"] == record["locator"] for row in rows))

    def test_rejects_missing_year_value(self):
        with self.assertRaisesRegex(ValueError, "Incomplete table"):
            table_chunks(
                "U.S. energy market indicators 2023 2024 2025 Coal 17% 15% Data source: EIA",
                {"id": "test", "locator": "report.pdf#page=3"},
            )

    def test_declines_comparison_without_touching_index(self):
        from unittest.mock import Mock
        from analyst.rag_agent import annual_table_fact

        client = Mock()
        result = annual_table_fact(
            "Как пересмотрели прогноз средней спотовой цены Brent на 2025 год "
            "в STEO за октябрь 2024 года?", client,
        )
        self.assertIsNone(result)
        client.request.assert_not_called()
