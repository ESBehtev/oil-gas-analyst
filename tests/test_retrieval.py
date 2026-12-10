import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5
import unittest
from unittest.mock import Mock, call

from analyst.retrieval import LocalReportSearch, ReportSearch, issue_date_range, ranked_evidence, report_answer
from scripts.index_reports import COLLECTION_PREFIX, index_reports


CHUNK = {
    "id": "test:v1:3:0",
    "title": "Short-Term Energy Outlook",
    "date": "2024-01-09",
    "locator": "https://www.eia.gov/outlooks/steo/archives/jan24.pdf#page=3",
    "text": "Brent crude oil spot price",
}


class RetrievalTests(unittest.TestCase):
    def test_issue_month_is_distinct_from_forecast_period(self):
        self.assertIsNone(issue_date_range("Какой прогноз цены на январь 2027 года?"))
        self.assertEqual(issue_date_range("В декабрьском отчёте 2026 какой прогноз на январь 2027?"),
                         ("2026-12-01", "2027-01-01"))
        self.assertEqual(issue_date_range("Что в майском выпуске 2024 года?"),
                         ("2024-05-01", "2024-06-01"))
        self.assertIsNone(issue_date_range("Сравни отчёт за май 2024 и отчёт за июнь 2024"))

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
