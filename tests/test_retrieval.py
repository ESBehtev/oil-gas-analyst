import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5
import unittest
from unittest.mock import Mock, call

from analyst.retrieval import LocalReportSearch, ReportSearch, issue_date_range, report_bounds, ranked_evidence, report_answer, price_evidence, requested_publisher
from scripts.index_reports import COLLECTION_PREFIX, index_reports


CHUNK = {
    "id": "test:v1:3:0",
    "title": "Short-Term Energy Outlook",
    "date": "2024-01-09",
    "locator": "https://www.eia.gov/outlooks/steo/archives/jan24.pdf#page=3",
    "text": "Brent crude oil spot price",
}


class RetrievalTests(unittest.TestCase):
    def test_latest_issue_broad_oil_demand_promotes_relevant_passage(self):
        demand = {**CHUNK, "id": "demand", "locator": "https://example.com/demand",
                  "text": "Global oil demand. Global liquid fuels consumption falls this year."}
        unrelated = {**CHUNK, "id": "unrelated", "locator": "https://example.com/notes",
                     "text": "Notes on methodology and economic assumptions."}
        result = ranked_evidence("Спрос на нефть в последнем отчёте EIA",
                                 [{"score": 0.9, "payload": unrelated}], [unrelated, demand], 2,
                                 dated_issue=True)
        self.assertEqual(result.items[0].locator, demand["locator"])

    def test_latest_issue_uses_requested_publisher_and_respects_explicit_date(self):
        records = [
            {**CHUNK, "publisher": "U.S. Energy Information Administration", "date": "2024-01-09"},
            {**CHUNK, "publisher": "U.S. Energy Information Administration", "date": "2026-11-10"},
            {**CHUNK, "publisher": "International Energy Agency", "date": "2026-12-01"},
        ]
        self.assertEqual(report_bounds("Что в последнем отчёте EIA?", records), ("2026-11-01", "2026-12-01"))
        self.assertEqual(report_bounds("Что в последнем отчёте EIA за январь 2024 года?", records),
                         ("2024-01-01", "2024-02-01"))
        self.assertEqual(report_bounds("Что в последнем отчёте OPEC?", records), ("9999-01-01", "9999-01-02"))

    def test_latest_issue_filters_dense_and_hybrid_candidates(self):
        from analyst.hybrid import HybridReportSearch
        publisher = "U.S. Energy Information Administration"
        old = {**CHUNK, "id": "old", "publisher": publisher, "text": "oil demand",
               "date": "2024-01-09", "locator": "https://example.com/old"}
        recent = {**old, "id": "recent", "date": "2026-11-10", "locator": "https://example.com/recent"}
        client, embedder = Mock(), Mock()
        client.request.return_value = {"points": []}
        embedder.encode.return_value = [[1.0]]
        question = "Спрос на нефть в последнем отчёте EIA oil demand"
        search = HybridReportSearch(client, embedder, records=[old, recent], reranker=None)
        result = search.search(question)
        self.assertEqual([item.locator for item in result.items], [recent["locator"]])
        self.assertIn({"key": "date", "range": {"gte": "2026-11-01", "lt": "2026-12-01"}},
                      client.request.call_args.args[2]["filter"]["must"])
    def test_publisher_and_issue_survive_natural_word_order(self):
        opec = "Что OPEC написала о Brent в отчёте за октябрь 2025 года?"
        iea = "Что говорится о мировой добыче нефти в обзоре IEA за январь 2025 года?"
        self.assertEqual(requested_publisher(opec), "Organization of the Petroleum Exporting Countries")
        self.assertEqual(issue_date_range(opec), ("2025-10-01", "2025-11-01"))
        self.assertEqual(requested_publisher(iea), "International Energy Agency")
        self.assertEqual(issue_date_range(iea), ("2025-01-01", "2025-02-01"))
        self.assertIsNone(requested_publisher("Сравни отчёты IEA и OPEC"))

    def test_world_supply_question_promotes_matching_highlight(self):
        demand = {**CHUNK, "id": "demand", "locator": "https://www.iea.org/demand",
                  "text": "Global oil demand rose in 2024."}
        supply = {**CHUNK, "id": "supply", "locator": "https://www.iea.org/supply",
                  "text": "World oil supply was 103.5 million barrels per day."}
        hits = [{"score": 0.9, "payload": demand}]
        result = ranked_evidence("Что говорится о мировой добыче нефти в обзоре IEA за январь 2025 года?",
                                 hits, [demand, supply], 2, dated_issue=True)
        self.assertEqual(result.items[0].locator, supply["locator"])

    def test_multiple_publishers_remain_scoped_in_dense_and_bm25(self):
        from analyst.hybrid import BM25
        opec = {**CHUNK, "id": "opec", "publisher": "Organization of the Petroleum Exporting Countries", "text": "oil demand"}
        eia = {**opec, "id": "eia", "publisher": "U.S. Energy Information Administration"}
        iea = {**opec, "id": "iea", "publisher": "International Energy Agency"}
        question = "Сравни отчёты OPEC и EIA о мировом спросе на нефть"
        self.assertEqual({r["id"] for r in BM25([opec, eia, iea]).search(question + " oil demand", None, 10)}, {"opec", "eia"})
        client = Mock()
        client.request.return_value = {"points": []}
        embedder = Mock()
        embedder.encode.return_value = [[0.1]]
        ReportSearch(client, embedder).dense_hits(question, None, 10)
        query = client.request.call_args.args[2]
        self.assertEqual(set(query["filter"]["must"][0]["match"]["any"]), {opec["publisher"], eia["publisher"]})

    def test_opec_front_month_average_is_price_evidence(self):
        text = "The ICE Brent front-month contract declined by $3.40, or 4.3%, m-o-m, to average $74.95/b"
        self.assertEqual(price_evidence("Цена Brent в отчёте OPEC", text), 1)
        self.assertEqual(price_evidence("Цена WTI в отчёте OPEC", text), 0)

    def test_issue_month_is_distinct_from_forecast_period(self):
        self.assertEqual(issue_date_range("Какая цена была в январском отчёте EIA за 2024 год? Brent"),
                         ("2024-01-01", "2024-02-01"))
        self.assertIsNone(issue_date_range("Какой прогноз цены на январь 2027 года?"))
        self.assertEqual(
            issue_date_range("Какую цену Urals для порта Приморск EIA указало в STEO за январь 2024 года?"),
            ("2024-01-01", "2024-02-01"),
        )
        self.assertEqual(issue_date_range("В декабрьском отчёте 2026 какой прогноз на январь 2027?"),
                         ("2026-12-01", "2027-01-01"))
        self.assertEqual(issue_date_range("Что в майском выпуске 2024 года?"),
                         ("2024-05-01", "2024-06-01"))
        self.assertIsNone(issue_date_range("Сравни отчёт за май 2024 и отчёт за июнь 2024"))

    def test_opec_issue_filters_dense_and_lexical_by_publisher(self):
        from analyst.hybrid import BM25

        opec = {**CHUNK, "publisher": "Organization of the Petroleum Exporting Countries",
                "date": "2025-03-12", "id": "opec", "text": "World oil demand"}
        eia = {**opec, "id": "eia", "publisher": "U.S. Energy Information Administration"}
        question = "Спрос на нефть в отчёте ОПЕК за март 2025 world oil demand"
        bounds = issue_date_range(question)
        self.assertEqual(bounds, ("2025-03-01", "2025-04-01"))
        self.assertEqual(BM25([eia, opec]).search(question, bounds, 5), [opec])
        client = Mock()
        client.request.return_value = {"points": []}
        embedder = Mock()
        embedder.encode.return_value = [[1.0]]
        ReportSearch(client, embedder).dense_hits(question, bounds, 5)
        body = client.request.call_args.args[2]
        self.assertIn({"key": "publisher", "match": {"value": opec["publisher"]}},
                      body["filter"]["must"])

    def test_expanded_retry_preserves_original_publisher_and_month(self):
        from analyst.hybrid import HybridReportSearch

        opec = {**CHUNK, "publisher": "Organization of the Petroleum Exporting Countries",
                "date": "2025-03-12", "id": "opec", "text": "World oil demand",
                "locator": "https://www.opec.org/march.pdf#page=42"}
        eia = {**opec, "id": "eia", "publisher": "U.S. Energy Information Administration",
               "locator": "https://www.eia.gov/march.pdf#page=3"}
        april = {**opec, "id": "april", "date": "2025-04-14",
                 "locator": "https://www.opec.org/april.pdf#page=42"}
        scope = "Спрос на нефть в OPEC MOMR за март 2025 года"
        query = scope + " STEO world oil demand"
        client = Mock()
        client.request.return_value = {"points": []}
        embedder = Mock()
        embedder.encode.return_value = [[1.0]]
        search = HybridReportSearch(client, embedder, records=[eia, opec, april], reranker=None)

        result = search.search(query, scope_question=scope)

        self.assertEqual([item.locator for item in result.items], [opec["locator"]])
        self.assertEqual(client.request.call_args.args[2]["filter"]["must"], [
            {"key": "date", "range": {"gte": "2025-03-01", "lt": "2025-04-01"}},
            {"key": "publisher", "match": {"value": opec["publisher"]}},
        ])

    def test_issue_month_filters_qdrant_and_local_price_candidates(self):
        january = {**CHUNK, "text": "Brent crude oil spot price (dollars per barrel) $82 $82 $79"}
        june = {**january, "id": "june", "date": "2024-06-11", "locator": "jun24.pdf#page=3"}
        records = [january, june]
        question = "Какой прогноз цены Brent в отчёте за январь 2024 года?"
        client = Mock()
        client.request.return_value = {"points": []}
        embedder = Mock()
        embedder.encode.return_value = [[1.0, 0.0]]
        result = ReportSearch(client, embedder, records=records).search(question)
        self.assertEqual([item.locator for item in result.items], [january["locator"]])
        self.assertEqual(client.request.call_args.args[2]["filter"], {
            "must": [{"key": "date", "range": {"gte": "2024-01-01", "lt": "2024-02-01"}}],
        })
        local = LocalReportSearch(records, embedder)
        self.assertEqual(local.search(question), result)
        missing = "Какой прогноз цены Brent в отчёте за февраль 2024 года?"
        self.assertFalse(local.search(missing).sufficient)
        self.assertFalse(ReportSearch(client, embedder, records=records).search(missing).sufficient)

    def test_dated_topic_can_add_a_page_outside_semantic_candidates(self):
        terminal_record = {**CHUNK, "id": "terminal", "locator": "jan24.pdf#page=4",
                           "text": "U.S. LNG exports rise as new export facilities enter service."}
        broad_record = {**CHUNK, "text": "U.S. LNG exports increase."}
        other_month = {**terminal_record, "id": "other", "date": "2024-06-11",
                       "locator": "jun24.pdf#page=4"}
        client = Mock()
        client.request.return_value = {"points": [{"score": 0.9, "payload": broad_record}]}
        embedder = Mock()
        embedder.encode.return_value = [[1.0, 0.0]]
        search = ReportSearch(client, embedder, records=[other_month, broad_record, terminal_record])
        question = "Что сказано про экспорт СПГ и новые терминалы в отчёте за январь 2024 года?"
        self.assertEqual([item.locator for item in search.search(question).items],
                         [terminal_record["locator"], broad_record["locator"]])
        self.assertEqual([item.locator for item in search.search("Что сказано про экспорт СПГ и новые терминалы?").items],
                         [broad_record["locator"]])

    def test_index_publishes_only_after_confirming_exact_count(self):
        client = Mock()
        embedder = Mock(size=2)
        embedder.encode.return_value = [[0.6, 0.8]]
        aliases = {"aliases": [{"alias_name": "steo", "collection_name": "old"}]}
        client.request.side_effect = [aliases, None, True, True, {"count": 1}, True]
        with TemporaryDirectory() as folder:
            dataset = Path(folder) / "steo.jsonl"
            dataset.write_text(json.dumps(CHUNK))
            count, name = index_reports(dataset, client, lambda: embedder)
        self.assertEqual(count, 1)
        embedder.encode.assert_called_once_with([CHUNK["text"]], "passage")
        self.assertEqual(client.request.call_args_list[-2], call(
            "POST", f"/collections/{name}/points/count", {"exact": True}
        ))
        self.assertEqual(client.request.call_args_list[-1], call(
            "POST", "/collections/aliases", {"actions": [
                {"delete_alias": {"alias_name": "steo"}},
                {"create_alias": {"alias_name": "steo", "collection_name": name}},
            ]}
        ))
        points = client.request.call_args_list[3].args[2]["points"]
        self.assertEqual(points[0]["payload"], CHUNK)

    def test_incomplete_count_does_not_change_alias(self):
        client = Mock()
        embedder = Mock(size=2)
        embedder.encode.return_value = [[0.6, 0.8]]
        client.request.side_effect = [{"aliases": []}, None, True, True, {"count": 0}]
        with TemporaryDirectory() as folder:
            dataset = Path(folder) / "steo.jsonl"
            dataset.write_text(json.dumps(CHUNK))
            with self.assertRaisesRegex(RuntimeError, "0 из 1"):
                index_reports(dataset, client, lambda: embedder)
        self.assertFalse(any(args.args[1] == "/collections/aliases" for args in client.request.call_args_list))

    def test_russian_query_preserves_source_and_handles_no_hits(self):
        client = Mock()
        client.request.side_effect = [{"points": [{"score": 0.8, "payload": CHUNK}]}, {"points": []}]
        embedder = Mock()
        embedder.encode.return_value = [[0.6, 0.8]]
        search = ReportSearch(client, embedder)
        answer = report_answer("Что в отчёте сказано о Brent?", search)
        self.assertEqual(answer.evidence[0].locator, CHUNK["locator"])
        self.assertEqual(answer.evidence[0].excerpt, CHUNK["text"])
        self.assertEqual(embedder.encode.call_args, call(["Что в отчёте сказано о Brent?"], "query"))
        self.assertEqual(client.request.call_args.args[2]["limit"], 20)
        self.assertEqual(report_answer("Вопрос без совпадений", search).evidence, ())

    def test_price_value_beats_source_note_even_outside_semantic_candidates(self):
        note = {**CHUNK, "id": "note", "locator": "report.pdf#page=32",
                "text": "WTI and Brent crude oil spot prices are from Refinitiv. Retail gasoline prices $3.50."}
        table = {**CHUNK, "text": "Brent crude oil spot price (dollars per barrel) $82 $82 $79"}
        result = ranked_evidence("Что говорится о цене Brent?", [{"score": 0.99, "payload": note}],
                                 [note, table], 5)
        self.assertEqual(result.items[0].locator, CHUNK["locator"])
        self.assertEqual(result.items[1].locator, note["locator"])

    def test_existing_vector_is_reused_on_corpus_refresh(self):
        client = Mock()
        embedder = Mock(size=2)
        point_id = str(uuid5(NAMESPACE_URL, CHUNK["id"]))
        client.request.side_effect = [
            {"aliases": [{"alias_name": "steo", "collection_name": COLLECTION_PREFIX + "previous"}]},
            None, True, [{"id": point_id, "vector": [0.6, 0.8]}], True, {"count": 1}, True,
        ]
        with TemporaryDirectory() as folder:
            dataset = Path(folder) / "steo.jsonl"
            dataset.write_text(json.dumps(CHUNK))
            index_reports(dataset, client, lambda: embedder)
        embedder.encode.assert_not_called()
        points = client.request.call_args_list[4].args[2]["points"]
        self.assertEqual(points[0]["vector"], [0.6, 0.8])


class HybridRetrievalTests(unittest.TestCase):
    def test_bm25_adds_russian_query_match_within_the_requested_issue(self):
        from analyst.hybrid import HybridReportSearch

        gasoline = {**CHUNK, "id": "gasoline", "locator": "jan24.pdf#page=4",
                    "text": "Retail gasoline prices fall in the forecast."}
        duplicate = {**gasoline, "id": "duplicate"}
        june = {**gasoline, "id": "june", "date": "2024-06-11", "locator": "jun24.pdf#page=4"}
        client = Mock()
        client.request.return_value = {"points": [{"score": 0.9, "payload": CHUNK}]}
        embedder = Mock()
        embedder.encode.return_value = [[1.0, 0.0]]
        reranker = Mock(side_effect=lambda question, records: [
            float("gasoline" in record["text"]) for record in records
        ])
        search = HybridReportSearch(client, embedder, records=[CHUNK, gasoline, duplicate, june],
                                    reranker=reranker)
        result = search.search("Что сказано о розничных ценах на бензин в отчёте за январь 2024 года?")
        self.assertEqual([item.locator for item in result.items],
                         [gasoline["locator"], CHUNK["locator"]])
        self.assertEqual({record["id"] for record in reranker.call_args.args[1]},
                         {CHUNK["id"], "gasoline", "duplicate"})

    def test_empty_candidates_skip_reranker(self):
        from analyst.hybrid import HybridReportSearch

        client = Mock()
        client.request.return_value = {"points": []}
        embedder = Mock()
        embedder.encode.return_value = [[1.0, 0.0]]
        reranker = Mock()
        search = HybridReportSearch(client, embedder, records=[CHUNK], reranker=reranker)
        self.assertFalse(search.search("Какова температура?").sufficient)
        reranker.assert_not_called()
