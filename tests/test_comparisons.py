import unittest
from unittest.mock import Mock

from analyst.agent import build_agent, run_agent
from analyst.contracts import Evidence, Retrieval
from analyst.skills import compare_result
from analyst.telegram_bot import format_answer
from analyst.agent import AgentAnswer
from analyst.hybrid import HybridReportSearch
from analyst.retrieval import PUBLISHERS, issue_date_range, search_scopes


def row(publisher, day, text):
    domain = ("eia.gov", "opec.org")[publisher]
    return dict(publisher=PUBLISHERS[publisher][1], title="Report", date=day, text=text,
                id=day, locator=f"https://www.{domain}/{day}.pdf#page=3")


def answer(question, rows):
    search = HybridReportSearch(Mock(), Mock(), records=rows)
    search._one = Mock(return_value=Retrieval((), False))
    return run_agent(question, build_agent(search)), search._one


class ComparisonTests(unittest.TestCase):
    def test_later_source_matches_year_and_keeps_citations(self):
        q = "Сравни прогноз средней спотовой цены Brent на 2025 год в январском и июньском отчётах EIA за 2025 год"
        def item(month, page, text):
            return Evidence("report", "STEO", f"2025-{month}-10", f"https://www.eia.gov/{month}.pdf#page={page}", text)

        table = "energy market indicators 2024 2025 2026 Brent crude oil spot price (dollars per barrel) $81 $74 $66"
        prose = "We estimate the Brent crude oil price will average $66 per barrel (b) in 2025."
        items = (item("01", 3, table), item("06", 24, prose.replace("2025", "2026")),
                 item("05", 2, prose), item("06", 9, prose))
        self.assertFalse(compare_result(q, Retrieval(items[:3], True)))
        summary = compare_result(q, Retrieval(items, True))
        reports = Mock()
        reports.search.return_value = Retrieval(items, True)
        model = Mock()
        result = run_agent(q, build_agent(reports, model))
        self.assertEqual(result.message, summary)
        model.with_structured_output.return_value.invoke.assert_not_called()
        self.assertIn("$66 [4]", summary)
        self.assertIn("снижение на $8", summary)
        text, = format_answer(AgentAnswer(summary, ("reports",), items, response_mode="comparison"))
        self.assertIn("$66 [2]", text)
        self.assertIn(items[3].locator, text)
        self.assertNotIn(items[1].locator, text)
        self.assertNotIn(items[2].locator, text)

    def test_shared_year(self):
        for phrase in ("между январским и июньским отчётами EIA за 2025 год",
                       "в STEO за январь и июнь 2025 года"):
            parts = search_scopes("Сравни цены на 2026 год " + phrase)
            self.assertEqual([issue_date_range(p)[0] for p in parts], ["2025-01-01", "2025-06-01"])

    def test_forecast_months_are_not_issues(self):
        self.assertEqual(len(search_scopes("Каков прогноз Brent на январь и июнь 2025 года?")), 1)

    def test_prices_use_target_year_and_both_issues(self):
        q = "Сравни прогноз средней цены Brent на 2026 год между январским и июньским отчётами EIA за 2025 год"
        header = "energy market indicators 2024 2025 2026 Brent crude oil spot price (dollars per barrel) "
        rows = [row(0, "2025-01-14", header + "$81 $74 $66"), row(0, "2025-06-10", header + "$81 $66 $59")]
        result, calls = answer(q, rows)
        self.assertEqual(calls.call_count, 2)
        first, second = [call.args[0] for call in calls.call_args_list]
        self.assertIn("2025-01", first)
        self.assertNotIn("2025-06", first)
        self.assertIn("2025-06", second)
        self.assertIn("2026", second)
        self.assertIn("снижение на $7", result.message)
        partial, _ = answer(q, rows[:1])
        self.assertIn("Нет подтверждения из выпуска EIA 2025-06", partial.message)
        self.assertNotIn("снижение на", partial.message)

    def test_latest_by_publisher(self):
        q = "Сравни прогнозы EIA и OPEC по росту мирового спроса на нефть на 2025 год из последних отчётов"
        rows = [row(0, "2025-01-10", "Global liquid fuels consumption rises by 3 million b/d this year"),
                row(0, "2025-04-10", "Global liquid fuels consumption falls by 0.3 million b/d this year"),
                row(1, "2025-03-10", "In 2025, global oil demand growth is forecast at about 0.4 mb/d")]
        result, calls = answer(q, rows)
        self.assertEqual(calls.call_count, 2)
        first, second = [call.args[0] for call in calls.call_args_list]
        self.assertIn("liquid fuels consumption", first)
        self.assertNotIn("OPEC", first)
        self.assertIn("oil demand growth", second)
        self.assertNotIn("EIA", second)
        self.assertIn("0.7 млн", result.message)
        self.assertIn("Выше оценка OPEC", result.message)
        self.assertIn("2025-04-10", result.message)
        self.assertIn("2025-03-10", result.message)
