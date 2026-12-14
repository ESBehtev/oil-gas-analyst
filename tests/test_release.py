"""Cross-component tests with fixed dates and no network access."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from analyst.agent import build_agent, run_agent
from analyst.contracts import Evidence, Retrieval
from analyst.retrieval import LiveReports, report_bounds, PUBLISHERS
from analyst.snapshot import collection_name, persist_snapshot, snapshot_bytes, MODEL, MODEL_REVISION
from analyst.settings import request_budget, remaining
from analyst.web import EnergyWebSearch
from scripts.index_reports import index_reports


class EndToEndTests(unittest.TestCase):
    def test_compare_two_issues_from_same_publisher(self):
        from analyst.retrieval import search_scopes, issue_date_range, requested_publisher

        for second in ("STEO за март 2024", "за март 2024", "март 2024"):
            parts = search_scopes("Сравни цены Brent в STEO за январь 2024 и " + second)
            self.assertEqual([issue_date_range(q)[0][:7] for q in parts], ["2024-01", "2024-03"])
            self.assertEqual({requested_publisher(q) for q in parts}, {PUBLISHERS[0][1]})

    def test_comparison_names_missing_issue(self):
        reports = Mock()
        item = Evidence("report", "STEO", "2024-01-09", "https://www.eia.gov/jan24.pdf", "Brent $82")
        reports.search.return_value = Retrieval((item,), True)
        answer = run_agent("Сравни Brent в STEO за январь 2024 и за март 2030", build_agent(reports))
        self.assertIn("EIA 2030-03", answer.message)
        self.assertNotIn("EIA 2024-01", answer.message)

    def test_date_does_not_confirm_a_price(self):
        from analyst.agent import Synthesis
        from analyst.grounding import checked_findings

        sources = [dict(title="STEO", date="2024-01-09", excerpt="Brent $82 per barrel.")]
        synthesis = Synthesis(findings=[
            dict(text="Цена составила 9 долларов.", sources=[1]),
            dict(text="Цена составила 82 доллара.", sources=[1]),
        ])
        self.assertEqual(checked_findings(synthesis, sources, True), synthesis.findings[1:])

    def test_unsupported_forecasts(self):
        graph = build_agent(Mock())
        for end in ("на полтора месяца", "на два квартала", "на -1 месяц", "на один или три месяца",
                    "на 2 месяца на 2024-2-01", "и WTI на месяц"):
            with self.subTest(end=end):
                result = run_agent("Спрогнозируй Брент " + end, graph)
                self.assertEqual(result.steps, ("forecast",))
                self.assertIsNone(result.forecast)

    def test_unrelated_report(self):
        answer = run_agent("Напиши обзор фильмов о космосе", build_agent(Mock()))
        self.assertEqual(answer.steps, ())

    def test_benchmark_rejects_error_instead_of_expected_refusal(self):
        from scripts.evaluate_agent import refusal_matches, scope_matches

        error = Mock(message="Поиск недоступен.", forecast=None, evidence=())
        self.assertFalse(refusal_matches("wrong_issue", error))
        error.message = "Подтверждённых данных недостаточно."
        self.assertTrue(refusal_matches("wrong_issue", error))
        jan = Evidence("report", "STEO", "2024-01-09", "https://www.eia.gov/jan24.pdf", "Brent")
        mar = Evidence("report", "STEO", "2024-03-12", "https://www.eia.gov/mar24.pdf", "Brent")
        self.assertFalse(scope_matches("two_issues", [jan, jan]))
        self.assertTrue(scope_matches("two_issues", [jan, mar]))

    def test_current_price_clarification_and_stale_explanation(self):
        from analyst.agent import PRICE_CLARIFICATION
        from analyst.telegram_bot import resolve_followup, next_context
        from analyst.web import BRENT_TITLE

        web = Mock()
        item = Evidence("web", BRENT_TITLE, "2026-12-08", "https://fred.stlouisfed.org/series/DCOILBRENTEU", "Brent spot за 2026-12-08 — 101.36 USD/барр.")
        web.search.return_value = Retrieval((item,), False)
        reports = Mock()
        reports.search.return_value = Retrieval((), False)
        graph = build_agent(reports, web=web)
        for question in ("цены на сегодня", "Поищи в интернете цены на сегодня"):
            answer = run_agent(question, graph)
            self.assertEqual(answer.message, PRICE_CLARIFICATION)
            self.assertEqual(answer.steps, ())
            resolved, immediate = resolve_followup("Brent", next_context(question, answer))
            self.assertIsNone(immediate)
            self.assertIn("Brent", resolved)
            self.assertIn("цена", resolved)
        answer = run_agent("цена Brent на сегодня", graph)
        self.assertIn("задержкой", answer.message)
        self.assertIn("не котировка на текущий момент", answer.message)
        self.assertIn("2026-12-08", answer.message)
        self.assertEqual(answer.evidence, (item,))

    def test_graph_examples(self):
        report = Evidence(
            "report",
            "STEO",
            "2024-01-09",
            "https://www.eia.gov/jan24.pdf#page=3",
            "Global oil demand is expected to rise.",
        )
        news = Evidence(
            "web", "IEA", "2024-01-10", "https://www.iea.org/news", "Demand outlook updated."
        )
        reports, web = Mock(), Mock()
        reports.search.return_value = Retrieval((report,), True)
        web.search.return_value = Retrieval((news,), True)
        graph = build_agent(reports, web=web)
        for q, expected, kinds in [
            ("Что о нефти в STEO за январь 2024 года?", ("reports",), ["report"]),
            ("Какие свежие новости о нефти?", ("reports", "web"), ["web"]),
            (
                "Что говорится о спросе в последнем отчёте EIA и какие есть свежие новости?",
                ("reports", "web"),
                ["report", "web"],
            ),
            ("Спрогнозируй Brent на два месяца на 2024-01-01", ("forecast",), []),
            ("Как испечь хлеб?", (), []),
        ]:
            with self.subTest(q=q):
                a = run_agent(q, graph)
                self.assertEqual(a.steps, expected)
                self.assertEqual([e.kind for e in a.evidence], kinds)
                if a.forecast:
                    self.assertEqual(
                        [p["month"] for p in a.forecast["points"]], ["2024-02-01", "2024-03-01"]
                    )
                elif expected == ("forecast",):
                    self.fail(a.message)

    def test_partial_search_falls_back_to_rss(self):
        with patch("httpx.post") as post:
            post.return_value.json.return_value = {"results": [None, "bad", {"url": 123}]}
            fetch = Mock(return_value=b"<rss><channel/></rss>")
            self.assertFalse(
                EnergyWebSearch(fetch=fetch, search_key="dummy").search("Новости нефти").sufficient
            )
            fetch.assert_called_once()

    def test_old_issue_release_date(self):
        record = {
            "publisher": PUBLISHERS[0][1],
            "date": "1999-12-30",
            "title": "Short-Term Energy Outlook — 2000-01",
        }
        self.assertEqual(report_bounds("STEO за январь 2000", [record]), ("1999-12-30", "1999-12-31"))

    def test_deadline_is_per_request(self):
        with (
            patch.dict(os.environ, {"AGENT_TIMEOUT_SECONDS": "5"}),
            patch("analyst.settings.monotonic", side_effect=[1, 4, 8]),
        ):
            with request_budget():
                self.assertEqual(remaining(12), 2)
                with self.assertRaises(TimeoutError):
                    remaining(12)
        self.assertEqual(remaining(12), 12)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "steo.jsonl"
        self.raw = json.dumps({"id": "example", "text": "old"}).encode()
        self.path.write_bytes(self.raw)
        self.name = collection_name(self.raw)
        self.client = Mock()
        self.alias = {"aliases": [{"alias_name": "steo", "collection_name": self.name}]}

    def test_reads_original_index_only_when_hash_matches(self):
        legacy = b"\0".join([b"steo-index-v1", MODEL.encode(), MODEL_REVISION.encode(), self.raw])
        self.assertTrue(self.name.endswith(hashlib.sha256(legacy).hexdigest()))
        self.assertEqual(snapshot_bytes(self.path, self.name), self.raw)
        self.path.write_bytes(b"new")
        with self.assertRaises(RuntimeError):
            snapshot_bytes(self.path, self.name)

    def test_failed_publish_keeps_last_matching_snapshot_and_collection(self):
        persist_snapshot(self.path, self.raw)
        self.path.write_bytes(b'{"id":"other","text":"new"}')
        self.client.request.side_effect = [self.alias, RuntimeError("interrupted")]
        with self.assertRaises(RuntimeError):
            index_reports(self.path, self.client)
        with patch("analyst.retrieval.DATASET", self.path), patch("analyst.retrieval.E5") as e5:
            e5.return_value.encode.return_value = [[1.0]]
            reports = LiveReports()
            reports.client = self.client
            self.client.request.side_effect = [self.alias, {"points": []}]
            reports.search("Нефть")
            self.assertEqual(reports.records[0]["text"], "old")
            self.assertIn(self.name, self.client.request.call_args.args[1])

    def test_active_collection_is_recounted(self):
        self.client.request.side_effect = [self.alias, {"count": 0}]
        with self.assertRaisesRegex(RuntimeError, "0 из 1"):
            index_reports(self.path, self.client)


class ReviewTests(unittest.TestCase):
    def test_explicit_ouroboros_cli(self):
        from scripts.ouroboros_review_worker import cli_path
        import sys

        with patch.dict(os.environ, {"OUROBOROS_CLI": sys.executable}):
            self.assertEqual(cli_path(), sys.executable)
        with patch.dict(os.environ, {"OUROBOROS_CLI": "/missing/cli"}):
            with self.assertRaisesRegex(SystemExit, "OUROBOROS_CLI"):
                cli_path()

    def test_forecast_points_preserved_for_review(self):
        from analyst.review_queue import enqueue_review
        from analyst.agent import AgentAnswer

        with TemporaryDirectory() as folder, patch.dict(os.environ, {"OUROBOROS_REVIEW_QUEUE": folder}):
            answer = AgentAnswer(
                "Тест", ("forecast",), forecast={"points": [{"month": "2025-01-01", "value": 70}]}
            )
            enqueue_review("Прогноз", answer)
            data = json.loads(next(Path(folder).glob("*.pending.json")).read_text())
            self.assertEqual(data["forecast"], answer.forecast)
