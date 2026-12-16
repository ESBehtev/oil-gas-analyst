"""Offline acceptance checks. Run from repo root via unittest discover. No real API calls."""

import os
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

from analyst.agent import (
    Route,
    Synthesis,
    Finding,
    build_agent,
    run_agent,
    split_mixed_question,
    calculate_brent,
)
from analyst.contracts import Evidence, Retrieval
from analyst.forecast import DATASET, backtest, load_series, StaleForecastData, require_fresh_series
from analyst.retrieval import report_bounds, requested_publishers, PUBLISHERS
from analyst.web import EnergyWebSearch, price_evidence, tavily_search
from scripts.evaluate_agent import scope_matches

EMPTY = Retrieval((), False)
REPORT = Evidence(
    "report",
    "STEO",
    "2024-01-09",
    "https://www.eia.gov/jan24.pdf#page=3",
    "Brent crude oil spot price (dollars per barrel) $82 for 2024.",
)
MIXED = "Что говорится о спросе в последнем отчёте EIA и какие есть свежие новости?"
CSV = b"observation_date,DCOILBRENTEU\n2026-12-01,77.00\n2026-12-15,100.00\n"


class Acceptance(unittest.TestCase):
    def setUp(self):
        env = patch.dict(
            os.environ, {"LANGFUSE_PUBLIC_KEY": "", "RAG_AGENTIC": "0", "RAG_TABLE_AGENT": "0"}
        )
        env.start()
        self.addCleanup(env.stop)
        self.reports = Mock()
        self.reports.search.return_value = EMPTY
        self.web = Mock()
        self.web.search.return_value = EMPTY
        self.graph = build_agent(self.reports, None, self.web)

        # Freeze the last known month for deterministic tests on later runs.
        def frozen(plan):
            latest = load_series(DATASET)[0][-1]
            from analyst.forecast import shift_month

            return calculate_brent(plan, DATASET, today=shift_month(latest, 1))

        stub = patch("analyst.agent.calculate_brent", side_effect=frozen)
        stub.start()
        self.addCleanup(stub.stop)

    def ask(self, q):
        return run_agent(q, self.graph)

    def test_numeric_month(self):
        self.assertEqual(len(self.ask("Спрогнозируй Brent на 1 месяц").forecast["points"]), 1)

    def test_one_month_in_words(self):
        self.assertEqual(len(self.ask("Спрогнозируй Brent на один месяц").forecast["points"]), 1)

    def test_two_months_in_words(self):
        self.assertEqual(len(self.ask("Спрогнозируй Brent на два месяца").forecast["points"]), 2)

    def test_long_horizon_words(self):
        self.assertFalse(self.ask("Спрогнозируй Brent на шесть месяцев").forecast)

    def test_long_horizon_digits(self):
        self.assertFalse(self.ask("Спрогнозируй Brent на 6 месяцев").forecast)

    def test_year(self):
        self.assertFalse(self.ask("Спрогнозируй Brent на год").forecast)

    def test_explicit_historical_cutoff(self):
        a = self.ask("Спрогнозируй Brent на 2 месяца на 2024-01-01")
        self.assertEqual([p["month"] for p in a.forecast["points"]], ["2024-02-01", "2024-03-01"])

    def test_invalid_cutoff(self):
        a = self.ask("Спрогнозируй Brent на 2 месяца на 2025-02-30")
        self.assertIsNone(a.forecast)
        self.assertRegex(a.message.lower(), "дат|срез")

    def test_scenario_no_grade(self):
        a = self.ask("Оцени диапазон цен при сокращении добычи на 1 млн б/с")
        self.assertRegex(a.message.lower(), "brent|марку|сорт|добыч|уточн")

    def test_non_brent(self):
        self.assertFalse(self.ask("Спрогнозируй WTI на 2 месяца").forecast)

    def test_mixed_split(self):
        reports, news = split_mixed_question(MIXED)
        self.assertIsNotNone(news)
        self.assertNotIn("новости", reports)

    def test_report_part_only(self):
        self.ask("Сопоставь отчёт EIA о нефти со сведениями из отчёта OPEC и свежими новостями о нефти")
        self.assertNotIn("новост", self.reports.search.call_args.args[0])

    def test_publisher_is_not_subject(self):
        q = "Что EIA пишет про ОПЕК+ в последнем отчёте EIA?"
        self.assertEqual(requested_publishers(q), (PUBLISHERS[0][1],))

    def test_latest_month_scope(self):
        q = "Что EIA пишет про ОПЕК+ в последнем отчёте EIA?"
        records = [{"publisher": PUBLISHERS[0][1], "date": "2024-01-09"}]
        self.assertEqual(report_bounds(q, records), ("2024-01-01", "2024-02-01"))

    def test_last_issue_local(self):
        self.reports.search.return_value = Retrieval((REPORT,), True)
        a = self.ask("Что говорится о спросе на нефть в последнем отчёте EIA?")
        self.assertEqual(a.steps[0], "reports")

    def test_report_not_forecast(self):
        self.reports.search.return_value = Retrieval((REPORT,), True)
        a = self.ask("Что в STEO за январь 2024 года говорится о прогнозе цены Brent?")
        self.assertEqual(a.steps, ("reports",))
        self.web.search.assert_not_called()

    def test_news_must_not_substitute_pinned_issue(self):
        a = self.ask("Что OPEC пишет про нефть в отчёте за октябрь 2025 года?")
        self.assertEqual(a.steps, ("reports",))
        self.assertFalse(a.evidence)

    def test_stale_price_standalone(self):
        r = price_evidence(CSV, date(2026, 12, 14))
        self.assertFalse(r.sufficient)
        self.assertEqual(r.items[0].date, "2026-12-01")

    def test_stale_price_mixed(self):
        self.reports.search.return_value = Retrieval((REPORT,), True)
        self.web.search.return_value = price_evidence(CSV, date(2026, 12, 14))
        a = self.ask("Сравни отчёт EIA о Brent и цену Brent сейчас")
        self.assertIn("web", a.steps)
        self.assertIn("2026-12-01", a.message)
        self.assertIn("77.00", a.message)
        self.assertIn("не подтвердил", a.message)
        self.assertFalse(
            any(e.kind == "web" for e in a.evidence),
            "Stale price should not be passed as verified context",
        )

    def test_no_web_on_topic_outside(self):
        self.assertEqual(self.ask("Как испечь хлеб?").steps, ())

    def test_reject_empty_scope(self):
        self.assertFalse(scope_matches("eia_brent_2024", ()))

    def test_tavily_null(self):
        with patch("httpx.post") as post:
            post.return_value.json.return_value = {"results": None}
            self.assertFalse(tavily_search("fake", "нефть", date(2026, 12, 14)).sufficient)

    def test_tavily_source_domain(self):
        with patch("httpx.post") as post:
            post.return_value.json.return_value = {
                "results": [
                    dict(
                        title="Oil",
                        content="Oil",
                        published_date="2026-12-12",
                        url="https://news.example.org/oil",
                    )
                ]
            }
            self.assertFalse(tavily_search("fake", "нефть", date(2026, 12, 14)).sufficient)

    def test_web_timeout(self):
        self.web.search.side_effect = TimeoutError()
        a = self.ask("Сколько стоит Brent сегодня?")
        self.assertIn("недоступен", a.message)

    def test_bad_number_good_id(self):
        self.reports.search.return_value = Retrieval((REPORT,), True)
        model = Mock()

        def bind(schema, **kwargs):
            m = Mock()
            m.invoke.return_value = {
                Route: Route(intent="research"),
                Synthesis: Synthesis(
                    findings=[
                        Finding(text="Прогноз Brent на 2024 год составляет 999 USD/барр.", sources=[1])
                    ]
                ),
            }[schema]
            return m

        model.with_structured_output.side_effect = bind
        a = run_agent(
            "Что говорит STEO за январь 2024 года о Brent?", build_agent(self.reports, model, self.web)
        )
        self.assertNotIn("999", a.message)

    def test_holdout_does_not_change_method(self):
        _, p = load_series(DATASET)
        original = backtest(p)
        changed = backtest(p[:-36] + [v * 1.7 for v in p[-36:]])
        self.assertEqual(original[0], changed[0])
        self.assertEqual(
            original[2]["naive"][0]["volatility_window_months"],
            changed[2]["naive"][0]["volatility_window_months"],
        )

    def test_stale_snapshot_blocked(self):
        with self.assertRaises(StaleForecastData):
            require_fresh_series([date(2026, 11, 1)], today=date(2027, 1, 1))

    def test_stale_price_alone_warns(self):
        self.web.search.return_value = price_evidence(CSV, date(2026, 12, 14))
        a = self.ask("Сколько стоит Brent сейчас?")
        self.assertIn("не подтверждена", a.message)
        self.assertIn("2026-12-01", a.message)

    def test_report_and_web_must_be_labelled(self):
        from analyst.telegram_bot import format_answer

        self.reports.search.return_value = Retrieval((REPORT,), True)
        self.web.search.return_value = Retrieval(
            (Evidence("web", "Daily", "2024-01-11", "https://www.eia.gov/daily", "Energy news"),), True
        )
        body = " ".join(format_answer(self.ask(MIXED))).lower()
        self.assertIn("отчёт", body)
        self.assertIn("веб", body)

    def test_report_cli_other_publisher(self):
        from analyst.retrieval import report_answer

        self.reports.search.return_value = Retrieval(
            (
                Evidence(
                    "report",
                    "OPEC MOMR",
                    "2025-03-12",
                    "https://www.opec.org/example.pdf#page=1",
                    "OPEC statement",
                ),
            ),
            True,
        )
        self.assertNotIn("EIA", report_answer("Что пишет OPEC о нефти?", self.reports).message)

    def test_web_quote_unsupported_grade(self):
        web = EnergyWebSearch(
            fetch=Mock(side_effect=AssertionError("unexpected network")), search_key=""
        )
        self.assertFalse(web.search("Какая цена WTI сегодня?").items)

    def test_double_publisher_latest(self):
        q = "Сравни последние отчёты EIA и OPEC о спросе на нефть"
        from analyst.retrieval import ReportSearch

        rows = [
            dict(
                publisher=PUBLISHERS[p][1],
                date=day,
                title=title,
                locator=title,
                id=title,
                text="Global oil demand is growing.",
            )
            for p, day, title in [
                (0, "2003-01-08", "EIA old"),
                (0, "2024-01-09", "EIA new"),
                (1, "2023-12-15", "OPEC new"),
            ]
        ]
        s = ReportSearch(Mock(), Mock(), records=rows)

        def search(question, bounds, *args, **kwargs):
            return [
                dict(payload=r, score=0.95)
                for r in rows
                if not bounds or bounds[0] <= r["date"] < bounds[1]
            ]

        s.dense_hits = search
        self.assertEqual({e.title for e in s.search(q).items}, {"EIA new", "OPEC new"})

    def table(self, question):
        from analyst.rag_agent import annual_table_fact
        from hashlib import sha256
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d:
            raw = b"fixture"
            (Path(d) / "eia-steo-2024-01.pdf").write_bytes(raw)
            c = Mock()
            record = dict(
                id="1",
                title="STEO",
                date="2024-01-09",
                locator=REPORT.locator,
                sha256=sha256(raw).hexdigest(),
            )
            c.request.return_value = {"points": [{"payload": record}]}
            page = Mock()
            page.extract_text.return_value = (
                "U.S. energy market indicators 2023 2024 2025 "
                "Brent crude oil spot price (dollars per barrel) $82 $82 $79 "
                "Shares of U.S. electricity generation Natural gas 40% 42% 41% Data source: EIA"
            )
            with patch("pypdf.PdfReader") as pdf:
                pdf.return_value.pages = [None, None, page]
                return annual_table_fact(question, c, Path(d))

    def test_foreign_metric_must_skip_table(self):
        self.assertIsNone(
            self.table(
                "Какая доля природного газа в экспорте России на 2025 год в STEO за январь 2024 года?"
            )
        )

    def test_multi_grade_must_skip_table(self):
        self.assertIsNone(
            self.table("Какой прогноз цены Brent и WTI на 2025 год в STEO за январь 2024 года?")
        )

    def test_precise_table(self):
        row = self.table("Какой прогноз цены Brent на 2025 год в STEO за январь 2024 года?")
        self.assertEqual((row.year, row.value, row.source.locator), ("2025", "79", REPORT.locator))
