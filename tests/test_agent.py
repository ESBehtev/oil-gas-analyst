from datetime import date
import unittest
from unittest.mock import Mock

from analyst.agent import MAX_SOURCE_CHARS, Route, StaleForecastData, Synthesis, build_agent, calculate_brent, run_agent
from analyst.contracts import Evidence, Retrieval


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.item = Evidence("report", "STEO", "2024-01-09", "eia.pdf#page=3", "Brent: $82.")
        self.reports = Mock()
        self.reports.search.return_value = Retrieval((self.item,), True)

    def test_published_forecast_routes_to_reports(self):
        answer = run_agent("Какой прогноз Brent в отчёте за январь 2024 года?", build_agent(self.reports))
        self.assertEqual(answer.steps, ("reports",))
        self.assertEqual(answer.evidence, (self.item,))

    def test_own_forecast_uses_bounded_horizon(self):
        answer = run_agent("Спрогнозируй Brent на 2 месяца по состоянию на 2025-12-01",
                           build_agent(self.reports))
        self.assertEqual(answer.steps, ("forecast",))
        self.assertEqual(len(answer.forecast["points"]), 2)
        self.reports.search.assert_not_called()

    def test_future_forecast_requires_complete_previous_month(self):
        route = Route(intent="forecast", benchmark="Brent", horizon_months=2)
        fresh = calculate_brent(route, today=date(2026, 12, 9))
        self.assertEqual([point["month"] for point in fresh["points"]], ["2026-12-01", "2027-01-01"])
        with self.assertRaisesRegex(StaleForecastData, "2026-11"):
            calculate_brent(route, today=date(2027, 1, 1))
        historical = route.model_copy(update={"as_of": date(2025, 12, 1)})
        result = calculate_brent(historical, today=date(2027, 1, 1))
        self.assertEqual(result["points"][0]["month"], "2026-01-01")

    def test_missing_index_and_outside_questions(self):
        self.reports.search.side_effect = RuntimeError("Unavailable")
        graph = build_agent(self.reports)
        self.assertIn("недоступен", run_agent("Что влияет на Brent?", graph).message)
        self.assertEqual(run_agent("Как приготовить рис?", graph).steps, ())

    def test_freshness_requires_web_evidence(self):
        graph = build_agent(self.reports)
        self.assertIn("ещё не подключён", run_agent("Сколько стоит Brent сегодня?", graph).message)
        web = Mock()
        web.search.return_value = Retrieval((), False)
        result = run_agent("Сколько стоит Brent сегодня?", build_agent(self.reports, web=web))
        self.assertEqual(result.steps, ("web",))
        self.assertFalse(result.evidence)
        self.assertIn("не подтвердил", result.message)

    def test_provider_route_and_synthesis_use_returned_source_id(self):
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        planner.invoke.return_value = Route(intent="research")
        writer.invoke.return_value = Synthesis(findings=[{"text": "В отчёте указано $82.", "sources": [1]}])
        graph = build_agent(self.reports, model)
        result = run_agent("Какая цена?", graph)
        self.assertEqual(result.message, "В отчёте указано $82. [1]")
        self.assertEqual(result.response_mode, "model")
        writer.invoke.return_value = Synthesis(findings=[{"text": "Без источника.", "sources": [2]}])
        result = run_agent("Какая цена?", graph)
        self.assertEqual(result.message, "Найдены материалы по запросу.")
        self.assertEqual(result.response_mode, "local")
        planner.invoke.side_effect = TimeoutError
        self.assertEqual(run_agent("Что влияет на Brent?", graph).steps, ("reports",))

    def test_synthesis_payload_is_bounded_and_logs_contain_only_metrics(self):
        long_text = "PRIVATE_" * MAX_SOURCE_CHARS
        item = Evidence("report", "STEO", "2024-01-09", "eia.pdf#page=3", long_text)
        self.reports.search.return_value = Retrieval((item,), True)
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        planner.invoke.return_value = Route(intent="research")
        writer.invoke.return_value = Synthesis(findings=[{"text": "Выдержка.", "sources": [1]}])
        with self.assertLogs("analyst.agent", level="INFO") as logs:
            answer = run_agent("PRIVATE_QUESTION", build_agent(self.reports, model))
        payload = writer.invoke.call_args.args[0][-1][1]
        self.assertNotIn(long_text, payload)
        self.assertEqual(answer.evidence[0].excerpt, long_text)
        self.assertIn("request_id=", logs.output[0])
        self.assertNotIn("PRIVATE_", logs.output[0])

    def test_russian_question_retries_english_synthesis_once(self):
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        planner.invoke.return_value = Route(intent="research")
        english = Synthesis(findings=[{"text": "Brent averaged $82.", "sources": [1]}])
        russian = Synthesis(findings=[{"text": "Средняя цена Brent составила $82.", "sources": [1]}])
        writer.invoke.side_effect = [english, russian, english, english]
        graph = build_agent(self.reports, model)
        question = "Какова средняя цена Brent?"
        self.assertEqual(run_agent(question, graph).message, "Средняя цена Brent составила $82. [1]")
        fallback = run_agent(question, graph)
        self.assertEqual(fallback.response_mode, "local")
        self.assertEqual(fallback.evidence, (self.item,))
        self.assertEqual(writer.invoke.call_count, 4)
