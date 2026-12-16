from datetime import date
import unittest
from unittest.mock import Mock, call, patch

from analyst.agent import EvidenceReview, MAX_SOURCE_CHARS, Route, StaleForecastData, Synthesis, build_agent, calculate_brent, offline_route, run_agent, scenario_inputs
from analyst.contracts import Evidence, Retrieval
from analyst.forecast import DATASET, supply_scenario
from analyst.retrieval import LiveReports


class AgentTests(unittest.TestCase):
    def test_future_price_and_world_production_scenario_are_forecast(self):
        from analyst.agent import automatic_scenario_shock
        future = offline_route("Назови точную цену Brent через три месяца")
        self.assertEqual((future.intent, future.horizon_months), ("forecast", 3))
        question = "Как может измениться прогноз Brent при сокращении мировой добычи на 1 млн баррелей в сутки?"
        self.assertEqual(automatic_scenario_shock(question), 1.0)
        self.assertTrue(offline_route(question).scenario)
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        with patch("analyst.agent.calculate_brent", return_value={"benchmark": "Brent", "as_of": "2026-11-01", "method": "naive", "points": [], "source": "source"}):
            result = run_agent("Назови точную цену Brent через три месяца", build_agent(Mock(), model, web=Mock()))
        self.assertEqual(result.steps, ("forecast",))
        self.assertIn("Точную будущую цену определить нельзя", result.message)
    def setUp(self):
        self.item = Evidence("report", "STEO", "2024-01-09", "eia.pdf#page=3", "Brent: $82.")
        self.reports = Mock()
        self.reports.search.return_value = Retrieval((self.item,), True)

    def test_help_questions_explain_capabilities_without_tools_or_model(self):
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        graph = build_agent(self.reports, model, web=Mock())
        for question in ("что ты умеешь?", "Как с тобой работать?", "Привет, что ты можешь делать?"):
            with self.subTest(question=question):
                result = run_agent(question, graph)
                self.assertEqual(result.steps, ())
                self.assertIn("Brent", result.message)
                self.assertIn("отчётах", result.message)
        planner.invoke.assert_not_called()
        self.reports.search.assert_not_called()

    def test_help_pattern_does_not_consume_a_specific_research_question(self):
        from analyst.agent import HELP_QUESTION
        self.assertIsNone(HELP_QUESTION.fullmatch("Что ты умеешь рассказать о Brent?"))

    def test_simple_definitions_and_outlook_are_not_misclassified(self):
        graph = build_agent(self.reports)
        brent = run_agent("Что такое Brent и почему о нём говорят в новостях? Объясни простыми словами.", graph)
        opec = run_agent("Что такое ОПЕК и зачем она влияет на добычу нефти?", graph)
        self.assertIn("эталонная марка", brent.message)
        self.assertIn("стран, не входящих в ОПЕК", opec.message)
        self.assertEqual(brent.steps, ())
        self.assertEqual(opec.steps, ())
        self.assertIn("сжиженный природный газ", run_agent("Что такое СПГ?", graph).message)
        self.assertEqual(offline_route("Какая может быть средняя цена Brent в следующие 3 месяца? Сделай расчёт.").intent, "forecast")
        self.assertEqual(offline_route("Что такое СПГ и куда его экспортируют из США?").intent, "research")

    def test_model_cannot_turn_brent_research_into_generic_help(self):
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        planner.invoke.return_value = Route(intent="help")
        result = run_agent("Что ты умеешь рассказать о Brent?", build_agent(self.reports, model))
        self.assertIn("reports", result.steps)

    def test_lng_definition_is_given_even_if_exports_are_not_found(self):
        self.reports.search.return_value = Retrieval((), False)
        answer = run_agent("Что такое СПГ и куда его экспортируют из США?", build_agent(self.reports))
        self.assertIn("СПГ — сжиженный природный газ", answer.message)
        self.assertEqual(answer.steps, ("reports",))

    def test_existing_lng_definition_is_not_duplicated(self):
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        planner.invoke.return_value = Route(intent="research")
        writer.invoke.return_value = Synthesis(findings=[{"text": "СПГ — сжиженный природный газ.", "sources": [1]}])
        graph = build_agent(self.reports, model)
        result = run_agent("Что такое СПГ и куда его экспортируют из США?", graph)
        self.assertEqual(result.message.count("СПГ — сжиженный природный газ"), 1)
        writer.invoke.return_value = Synthesis(findings=[{"text": "СПГ — это сжиженный природный газ.", "sources": [1]}])
        result = run_agent("Что такое СПГ и куда его экспортируют из США?", graph)
        self.assertEqual(result.message.count("сжиженный природный газ"), 1)

    def test_domain_explanation_searches_reports_before_general_answer(self):
        from analyst.agent import GeneralExplanation
        model = Mock()
        planner, writer, explainer = Mock(), Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer, explainer, explainer]
        explainer.invoke.return_value = GeneralExplanation(
            text="Нефтепереработка разделяет нефть на продукты с разными свойствами.", sources=[1])
        result = run_agent("Объясни простыми словами как работает нефтепереработка", build_agent(self.reports, model))
        self.assertEqual(result.steps, ("reports",))
        self.assertIn("[1]", result.message)
        self.assertEqual(result.evidence, (self.item,))
        self.reports.search.assert_called_once()

    def test_unverified_general_explanation_is_labelled_and_no_made_up_numbers(self):
        from analyst.agent import GeneralExplanation
        model = Mock()
        planner, writer, explainer = Mock(), Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer, explainer, explainer]
        explainer.invoke.side_effect = [GeneralExplanation(text="Нефть перерабатывают в топливо.", sources=[]),
                                       GeneralExplanation(text="Нефть стоит 42 доллара.", sources=[])]
        graph = build_agent(self.reports, model)
        question = "Объясни как работает нефтепереработка"
        self.assertIn("без подтверждения", run_agent(question, graph).message)
        self.assertIn("Не удалось", run_agent(question, graph).message)

    def test_russian_explanation_retries_english_and_rejects_repeated_mismatch(self):
        from analyst.agent import GeneralExplanation
        model = Mock()
        planner, writer, explainer = Mock(), Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer, explainer, explainer]
        explainer.invoke.side_effect = [
            GeneralExplanation(text="Oil is refined into fuel.", sources=[]),
            GeneralExplanation(text="Нефть перерабатывают в топливо.", sources=[]),
            GeneralExplanation(text="Oil is refined.", sources=[]),
            GeneralExplanation(text="Oil becomes fuel.", sources=[]),
        ]
        graph = build_agent(self.reports, model)
        question = "Объясни как работает нефтепереработка"
        self.assertIn("Нефть перерабатывают", run_agent(question, graph).message)
        self.assertIn("Не удалось", run_agent(question, graph).message)
        self.assertEqual(explainer.invoke.call_count, 4)

    def test_specific_time_and_outside_questions_are_not_general_explanations(self):
        from analyst.agent import is_concept_question
        self.assertFalse(is_concept_question("Почему цена нефти растёт сегодня?"))
        self.assertFalse(is_concept_question("Что OPEC сообщала в отчёте за 2025 год?"))
        self.assertFalse(is_concept_question("Объясни как приготовить рис"))
        self.assertTrue(is_concept_question("Чем нефть отличается от природного газа?"))
        self.assertTrue(is_concept_question("Объясни, как работает газопровод"))
        self.assertTrue(is_concept_question("Какие бывают нефтяные скважины?"))
        self.assertTrue(is_concept_question("Расскажи о нефтегазовой отрасли"))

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
        fresh = calculate_brent(route, DATASET, today=date(2026, 12, 9))
        self.assertEqual([point["month"] for point in fresh["points"]], ["2026-12-01", "2027-01-01"])
        with self.assertRaisesRegex(StaleForecastData, "2026-11"):
            calculate_brent(route, DATASET, today=date(2027, 1, 1))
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
        self.assertEqual(result.steps, ("reports", "web"))
        self.reports.search.assert_called()
        self.assertFalse(result.evidence)
        self.assertIn("не подтвердил", result.message)

    def test_mixed_question_searches_reports_then_web(self):
        web = Mock()
        item = Evidence("web", "News", "2026-12-10", "https://eia.gov/news", "Oil news")
        web.search.return_value = Retrieval((item,), True)
        result = run_agent("Сравни отчёт OPEC и актуальные новости", build_agent(self.reports, web=web))
        self.assertEqual(result.steps, ("reports", "web"))
        self.assertEqual(result.evidence, (self.item, item))

    def test_latest_quote_is_separate_from_historical_comparison(self):
        web = Mock()
        quote = Evidence("web", "Brent", "2026-12-10", "https://eia.gov/spot", "Daily spot")
        web.search.return_value = Retrieval((quote,), True)
        question = "Сравни прогноз средней цены Brent на 2025 год в январском и июньском отчётах EIA за 2025 год. Затем объясни, какие причины изменения цен указаны в июньском отчёте, и отдельно найди последнюю доступную цену Brent с датой. Для каждого вывода приведи источник."
        result = run_agent(question, build_agent(self.reports, web=web))
        self.assertEqual(result.steps, ("reports", "web"))
        self.assertEqual(result.evidence, (self.item, quote))
        web.search.assert_called_once_with("последнюю доступную цену Brent с датой. Для каждого вывода приведи источник.")

    def test_mixed_current_price_keeps_report_search(self):
        web = Mock()
        web.search.return_value = Retrieval((), False)
        result = run_agent("Сравни цену Brent в отчёте OPEC и цену Brent сейчас",
                           build_agent(self.reports, web=web))
        self.assertEqual(result.steps, ("reports", "web"))
        web.search.assert_called_once_with("цену Brent сейчас")

    def test_scenario_parses_decimals_and_rejects_repeated_assumptions(self):
        question = ("сокращение добычи на 1 млн баррелей в сутки; базовая добыча "
                    "100 млн баррелей в сутки за 2025-12; суммарная эластичность 0,15–0,25")
        self.assertEqual(scenario_inputs(question), (1.0, 100.0, "2025-12", 0.15, 0.25))
        self.assertIsNone(scenario_inputs(question + "; суммарная эластичность 0,1–0,2"))
        self.assertIsNone(scenario_inputs(question.replace("в сутки;", "в сутки и на 20 млн баррелей в сутки;", 1)))

    def test_production_cut_is_marked_as_scenario(self):
        route = offline_route("Спрогнозируй Brent при сокращении добычи на 2 млн баррелей в сутки")
        self.assertTrue(route.scenario)

    def test_supply_scenario_returns_separate_assumption_range(self):
        question = ("Спрогнозируй Brent на 2 месяца по состоянию на 2025-12-01 при "
                    "сокращении добычи на 1 млн баррелей в сутки; базовая добыча "
                    "100 млн баррелей в сутки за 2025-12; суммарная эластичность 0,1–0,2")
        result = run_agent(question, build_agent(self.reports))
        scenario = result.forecast["scenario"]
        base = result.forecast["points"][0]["value"]
        self.assertEqual(scenario["points"][0]["low"], round(base * 1.05, 2))
        self.assertEqual(scenario["points"][0]["high"], round(base * 1.10, 2))
        self.assertIn("не вероятность", result.message)
        self.assertEqual(len(scenario["points"]), 2)

    def test_supply_scenario_rejects_missing_or_mismatched_assumptions(self):
        graph = build_agent(self.reports)
        missing = run_agent("Спрогнозируй Brent при сокращении добычи", graph)
        self.assertIsNone(missing.forecast)
        self.assertIn("укажите", missing.message)
        wrong_period = run_agent("Спрогнозируй Brent на 1 месяц по состоянию на 2025-12-01 при "
                                 "сокращении добычи на 1 млн баррелей в сутки; базовая добыча "
                                 "100 млн баррелей в сутки за 2025-11; суммарная эластичность 0,1–0,2", graph)
        self.assertIsNone(wrong_period.forecast)
        self.assertIn("совпадать", wrong_period.message)

    def test_supply_scenario_autofills_and_labels_sources(self):
        base = {"benchmark": "Brent", "method": "naive", "as_of": "2026-11-01", "unit": "USD/bbl",
                "source": "https://example.org", "points": [{"month": "2026-12-01", "value": 80, "lower": 70, "upper": 90}]}
        with patch("analyst.agent.calculate_brent", return_value=base), patch("analyst.agent.current_world_crude_supply", return_value=100):
            answer = run_agent("Спрогнозируй Brent при сокращении добычи на 1 млн баррелей в сутки", build_agent(self.reports))
        self.assertTrue(answer.forecast["scenario"]["automatic"])
        self.assertIn("две иллюстративные калибровки", answer.message)
        self.assertIn("eia.gov", answer.message)
        self.assertEqual(offline_route("Что будет с Brent, если добыча сократится на 1 млн баррелей в день?").intent, "forecast")

    def test_supply_scenario_rejects_invalid_and_large_shocks(self):
        points = [{"month": "2026-01-01", "value": 80}]
        for args in ((0, 100, 0.1, 0.2), (11, 100, 0.1, 0.2),
                     (1, 100, 0, 0.2), (1, 100, 0.2, 0.1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                supply_scenario(points, *args)
        for value in (None, float("nan"), float("inf"), -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                supply_scenario([{"month": "2026-01-01", "value": value}], 1, 100, 0.1, 0.2)

    def test_unspecified_current_price_does_not_return_archival_reports(self):
        web = Mock()
        web.search.return_value = Retrieval((), False)
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        planner.invoke.return_value = Route(intent="fresh")
        result = run_agent("Поищи в интернете цены на сегодня", build_agent(self.reports, model, web))
        self.assertEqual(result.steps, ())
        self.assertIn("Уточните", result.message)
        self.assertFalse(result.evidence)

    def test_provider_route_and_synthesis_use_returned_source_id(self):
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        planner.invoke.return_value = Route(intent="research")
        writer.invoke.return_value = Synthesis(findings=[{"text": "В отчёте указано $82.", "sources": [1]}])
        graph = build_agent(self.reports, model)
        result = run_agent("Какая цена Brent в отчёте?", graph)
        self.assertEqual(result.message, "В отчёте указано $82. [1]")
        self.assertEqual(result.response_mode, "model")
        writer.invoke.return_value = Synthesis(findings=[{"text": "Без источника.", "sources": [2]}])
        result = run_agent("Какая цена Brent в отчёте?", graph)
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
        self.assertIn('"current_date_utc"', payload)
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

    def evidence_review_graph(self, *verdicts):
        model = Mock()
        planner, writer, reviewer = Mock(), Mock(), Mock()
        planner.invoke.return_value = Route(intent="research")
        reviewer.invoke.side_effect = verdicts
        writer.invoke.return_value = Synthesis(findings=[{"text": "В отчёте указано $82.", "sources": [1]}])
        model.with_structured_output.side_effect = [planner, writer, reviewer]
        with patch.dict("os.environ", {"RAG_AGENTIC": "1"}):
            return build_agent(self.reports, model), writer

    def test_mixed_review_checks_report_part_and_keeps_partial_answer(self):
        report = Evidence("report", "OPEC", "2025-03-12", "report.pdf#page=42", "Demand rose 1.4 mb/d")
        self.reports.search.return_value = Retrieval((report,), True)
        model, web = Mock(), Mock()
        planner, writer, reviewer = Mock(), Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer, reviewer]
        reviewer.invoke.return_value = EvidenceReview(decision="sufficient", sources=[1], search_terms="")
        writer.invoke.return_value = Synthesis(findings=[{"text": "Прогноз роста спроса — 1,4 млн баррелей в сутки.", "sources": [1]}])
        web.search.return_value = Retrieval((), False)
        with patch.dict("os.environ", {"RAG_AGENTIC": "1"}):
            graph = build_agent(self.reports, model, web)
        answer = run_agent("Сравни прогноз спроса из OPEC MOMR за март 2025 года с актуальными новостями о спросе на нефть", graph)
        self.assertIn("1,4", answer.message)
        self.assertIn("Веб-поиск не подтвердил", answer.message)
        self.assertEqual(answer.evidence, (report,))
        web.search.assert_called_once_with("актуальными новостями о спросе на нефть")
        payload = reviewer.invoke.call_args.args[0][-1][1]
        self.assertNotIn("актуальными новостями", payload)

    def test_agentic_search_retries_once_and_uses_verified_pages(self):
        relevant = Evidence("report", "STEO", "2024-01-09", "eia.pdf#page=7", "Brent: $82.")
        self.reports.search.side_effect = [Retrieval((self.item,), True), Retrieval((relevant,), True)]
        graph, writer = self.evidence_review_graph(
            EvidenceReview(decision="insufficient", sources=[], search_terms="Brent spot price"),
            EvidenceReview(decision="sufficient", sources=[1], search_terms=""),
        )
        question = "Какая цена Brent в отчёте за январь 2024 года?"
        result = run_agent(question, graph)
        self.assertEqual(self.reports.search.call_args.args[0], question + " Brent spot price")
        self.assertEqual(result.steps, ("reports", "reports-review", "reports-retry", "reports-review"))
        self.assertEqual(result.evidence, (relevant,))
        self.assertNotIn("недостаточно", result.message)
        writer.invoke.assert_called_once()

    def test_agentic_search_does_not_synthesize_from_unverified_pages(self):
        gap = EvidenceReview(decision="insufficient", sources=[], search_terms="Brent forecast")
        graph, writer = self.evidence_review_graph(gap, gap)
        result = run_agent("Какова цена Brent?", graph)
        self.assertIn("недостаточно", result.message)
        self.assertFalse(result.evidence)
        self.assertEqual(self.reports.search.call_count, 2)
        writer.invoke.assert_not_called()

    def test_agentic_search_rejects_citation_outside_requested_issue(self):
        graph, writer = self.evidence_review_graph(
            EvidenceReview(decision="sufficient", sources=[1], search_terms=""),
        )
        result = run_agent("Какая цена Brent в отчёте за июнь 2024?", graph)
        self.assertFalse(result.evidence)
        self.assertIn("недостаточно", result.message)
        writer.invoke.assert_not_called()

    def test_selective_rerank_runs_only_after_insufficient_evidence(self):
        gap = EvidenceReview(decision="insufficient", sources=[], search_terms="")
        enough = EvidenceReview(decision="sufficient", sources=[1], search_terms="")
        with patch.dict("os.environ", {"RAG_HYBRID": "retry"}):
            self.reports = LiveReports()
        question = "Какая цена Brent в отчёте за январь 2024 года?"
        for verdicts, expected_calls in (
            ((enough,), [call(question, hybrid=False)]),
            ((gap, enough), [call(question, hybrid=False), call(question, hybrid=True)]),
        ):
            with self.subTest(verdicts=verdicts), patch.object(
                self.reports, "_search", return_value=Retrieval((self.item,), True),
            ) as search:
                graph, writer = self.evidence_review_graph(*verdicts)
                self.assertEqual(run_agent(question, graph).evidence, (self.item,))
                self.assertEqual(search.call_args_list, expected_calls)
                writer.invoke.assert_called_once()

    def test_retry_expands_search_without_expanding_requested_scope(self):
        gap = EvidenceReview(decision="insufficient", sources=[], search_terms="STEO world oil demand")
        enough = EvidenceReview(decision="sufficient", sources=[1], search_terms="")
        with patch.dict("os.environ", {"RAG_HYBRID": "retry"}):
            self.reports = LiveReports()
        question = "Спрос на нефть в OPEC MOMR за март 2025 года"
        with patch.object(self.reports, "_search", return_value=Retrieval((self.item,), True)) as search:
            graph, _ = self.evidence_review_graph(gap, enough)
            run_agent(question, graph)
        self.assertEqual(search.call_args_list, [
            call(question, hybrid=False),
            call(question + " STEO world oil demand", hybrid=True, scope_question=question),
        ])

    def test_selective_rerank_warns_when_evidence_review_is_disabled(self):
        with patch.dict("os.environ", {"RAG_HYBRID": "retry", "RAG_AGENTIC": "0"}):
            with self.assertLogs("analyst.agent", level="WARNING") as logs:
                build_agent(LiveReports())
        self.assertIn("requires RAG_AGENTIC=1", logs.output[0])

    def test_table_fact_returns_verified_number_without_synthesis(self):
        from analyst.rag_agent import TableFact

        fact = TableFact("Средняя цена Brent", "2024", "82", "долл. США за баррель", self.item)
        self.reports = LiveReports()
        with patch.dict("os.environ", {"RAG_TABLE_AGENT": "1"}), patch(
            "analyst.agent.annual_table_fact", return_value=fact,
        ), patch.object(self.reports, "search") as search:
            graph, writer = self.evidence_review_graph()
            answer = run_agent("Какая цена Brent в STEO за январь 2024 года?", graph)
        self.assertIn("82 долл. США за баррель [1]", answer.message)
        self.assertEqual(answer.steps, ("reports", "reports-table"))
        self.assertEqual(answer.evidence, (self.item,))
        search.assert_not_called()
        writer.invoke.assert_not_called()

    def test_forecast_revision_notes_rounded_values(self):
        item = Evidence("report", "STEO", "2024-10-08", "oct24.pdf#page=4",
                        "Brent $78 Previous forecast $84 Percentage change -7.7%")
        self.reports.search.return_value = Retrieval((item,), True)
        model = Mock()
        planner, writer = Mock(), Mock()
        model.with_structured_output.side_effect = [planner, writer]
        planner.invoke.return_value = Route(intent="research")
        writer.invoke.return_value = Synthesis(findings=[{"text": "Прогноз пересмотрен.", "sources": [1]}])
        answer = run_agent("Как пересмотрели прогноз Brent?", build_agent(self.reports, model))
        self.assertIn("округлены", answer.message)
        self.assertIn("округлённые", writer.invoke.call_args.args[0][0][1])
