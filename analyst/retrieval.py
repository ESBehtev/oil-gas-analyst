"""Semantic retrieval for published STEO reports."""
import json
from datetime import date
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .contracts import Answer, Evidence, Retrieval


MODEL = "intfloat/multilingual-e5-small"
MODEL_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
QDRANT_URL = "http://127.0.0.1:6333"
DATASET = Path(__file__).resolve().parents[1] / "data/index/steo/steo.jsonl"
BENCHMARK = re.compile(r"\b(brent|wti)\b", re.IGNORECASE)
PRICE_TOPIC = re.compile(r"цен|котиров|стоимост|доллар|сколько стоит|\b(?:price|prices|quote|quotes)\b", re.IGNORECASE)
PRICE_TABLE = re.compile(r"^\s*\(dollars per barrel\)\s*\$\s*\d+", re.IGNORECASE)
PRICE_VALUE = re.compile(r"\$\s*\d+(?:\.\d+)?\s*(?:/b(?:bl)?\b|per barrel\b)", re.IGNORECASE)
SOURCE_NOTE = re.compile(r"\b(?:are from|as reported by|via EIA|source:)\b", re.IGNORECASE)
ISSUE_TOPICS = (
    (
        re.compile(r"добыч\w*\s+нефт\w*|предложени\w*\s+нефт\w*|\boil (?:supply|production)\b", re.I),
        re.compile(r"\b(?:world|global) oil (?:supply|production)\b", re.I),
        ((re.compile(r"миров\w*|глобальн\w*|\b(?:world|global)\b", re.I),
          re.compile(r"\b(?:world|global) oil (?:supply|production)\b", re.I)),),
    ),
    (
        re.compile(r"спрос\w*\s+на\s+нефть|\boil demand\b", re.I),
        re.compile(r"\b(?:world|global) (?:oil demand|(?:oil|liquid fuels) consumption)\b", re.I),
        (
            (re.compile(r"миров\w*|глобальн\w*|\b(?:world|global)\b", re.I),
             re.compile(r"\b(?:world|global) (?:oil demand|(?:oil|liquid fuels) consumption)\b", re.I)),
            (re.compile(r"прогноз|прогнозиров|оценк\w*|\bforecast", re.I),
             re.compile(r"\bforecast\b.{0,200}\b20\d{2}\b|\b20\d{2}\b.{0,200}\bforecast\b", re.I)),
        ),
    ),
    (
        re.compile(r"\b(?:спг|lng)\b|сжиж\w*\s+природн\w*\s+газ", re.I),
        re.compile(r"\b(?:lng|liquefied natural gas)\b", re.I),
        (
            (re.compile(r"экспорт|\bexports?\b", re.I), re.compile(r"\bexports?\b", re.I)),
            (re.compile(r"терминал|мощност|\bfacilit|\bterminal", re.I),
             re.compile(r"\b(?:facilit(?:y|ies)|terminals?|capacity)\b", re.I)),
        ),
    ),
    (
        re.compile(r"\bвиэ\b|возобновляем\w*|\brenewables?\b", re.I),
        re.compile(r"\brenewables?\b", re.I),
        (
            (re.compile(r"дол[яиюе]|процент|\bshare", re.I), re.compile(r"\bshares?\b|%", re.I)),
            (re.compile(r"выработк|электроэнерг|\bgeneration\b", re.I),
             re.compile(r"\belectricity generation\b|\bpower generation\b", re.I)),
        ),
    ),
)
MONTH_STEMS = (
    "январ", "феврал", "март", "апрел", "ма", "июн",
    "июл", "август", "сентябр", "октябр", "ноябр", "декабр",
)
MONTH_ENDINGS = ("[ьяе]", "[ьяе]", "[ае]?", "[ьяе]", "[йяе]", "[ьяе]",
                 "[ьяе]", "[ае]?", "[ьяе]", "[ьяе]", "[ьяе]", "[ьяе]")
MONTH_NAME = "|".join(stem + ending for stem, ending in zip(MONTH_STEMS, MONTH_ENDINGS))
MONTH_ADJECTIVE = "|".join(
    "май" if stem == "ма" else stem + "ов" if stem in ("март", "август") else stem
    for stem in MONTH_STEMS
)
ISSUE_MONTH = re.compile(
    rf"\b(?:(?:выпуск\w*|(?:отч[её]т|обзор)\w*(?:\s+(?:опек|opec|мэа|iea|eia))?|steo|momr|omr)\s+(?:за|от)\s+"
    rf"|(?:опубликовал\w*|опубликован\w*|вышел|вышла|вышло)\s+в\s+)"
    rf"(?P<month>{MONTH_NAME})\s+(?P<year>[1-9]\d{{3}})\b"
    rf"|\b(?P<adjective>{MONTH_ADJECTIVE})(?:ь?ск)(?:ий|ом|ого|ому|им)\s+"
    rf"(?:выпуск\w*|отч[её]т\w*|steo|momr|omr)(?:\s+(?:опек|opec|мэа|iea|eia))?(?:\s+за)?\s+(?P<issue_year>[1-9]\d{{3}})\b",
    re.IGNORECASE,
)


def issue_date_range(question):
    """Return date bounds when the question specifies exactly one publication month."""
    issues = set()
    for match in ISSUE_MONTH.finditer(question):
        name = (match["month"] or match["adjective"]).lower()
        year = int(match["year"] or match["issue_year"])
        month = next(i for i, stem in enumerate(MONTH_STEMS, 1) if name.startswith(stem))
        issues.add((year, month))
    if len(issues) != 1:
        return None
    year, month = issues.pop()
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    if next_year > 9999:
        return None
    return f"{year:04d}-{month:02d}-01", f"{next_year:04d}-{next_month:02d}-01"


PUBLISHERS = (
    (r"\bsteo\b|\bshort-term energy outlook\b|\beia\b",
     "U.S. Energy Information Administration"),
    (r"\bmomr\b|\b(?:опек|opec)\b",
     "Organization of the Petroleum Exporting Countries"),
    (r"\bomr\b|\b(?:мэа|iea)\b",
     "International Energy Agency"),
)


def requested_publishers(question):
    return tuple(publisher for pattern, publisher in PUBLISHERS if re.search(pattern, question, re.I))


def requested_publisher(question):
    publishers = requested_publishers(question)
    return publishers[0] if len(publishers) == 1 else None


def report_bounds(question, records):
    """Resolve an explicit issue or the latest indexed issue for one publisher."""
    explicit = issue_date_range(question)
    if explicit:
        return explicit
    if not (re.search(r"последн\w*|свеж\w*|новейш\w*|\blatest\b", question, re.I)
            and re.search(r"отч[её]т|обзор|выпуск|\b(?:steo|momr|omr)\b", question, re.I)):
        return None
    publisher = requested_publisher(question)
    if not publisher:
        return None
    dates = [record.get("date", "") for record in records
             if record.get("publisher") == publisher and record.get("date", "") <= date.today().isoformat()]
    if not dates:
        return ("9999-01-01", "9999-01-02")
    latest = date.fromisoformat(max(dates))
    end = date(latest.year + (latest.month == 12), latest.month % 12 + 1, 1)
    return latest.replace(day=1).isoformat(), end.isoformat()


def issue_records(records, bounds, publisher=None):
    if bounds is None and publisher is None:
        return records
    publishers = (publisher,) if isinstance(publisher, str) else publisher
    return [record for record in records
            if (bounds is None or bounds[0] <= record["date"] < bounds[1])
            and (not publishers or record.get("publisher") in publishers)]


def load_records(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def price_evidence(question, text):
    benchmark = BENCHMARK.search(question)
    if not benchmark or not PRICE_TOPIC.search(question):
        return 0
    name = re.escape(benchmark[0])
    # OPEC quotes futures explicitly; retain the contract so it cannot be confused with spot.
    futures = rf"\b{name}\b\s+front[- ]month\s+contract\b[^\n]{{0,150}}?\baverage\s*\$\s*\d"
    if re.search(futures, text, re.IGNORECASE):
        return 1
    pattern = rf"\b{name}\b(?:\s+(?:crude|oil|spot)){{0,3}}\s+prices?\b"
    for mention in re.finditer(pattern, text, re.IGNORECASE):
        tail = text[mention.end():mention.end() + 140]
        if PRICE_TABLE.match(tail):
            return 2
        value = PRICE_VALUE.search(tail)
        if value and not SOURCE_NOTE.search(tail[:value.start()]):
            return 1
    return 0


def ranked_evidence(question, hits, records, top_k, *, dated_issue=False):
    candidates = {hit["payload"]["id"]: (hit["score"], hit["payload"]) for hit in hits}
    price_candidates = {}
    if BENCHMARK.search(question) and PRICE_TOPIC.search(question):
        for record in records:
            strength = price_evidence(question, record["text"])
            if strength:
                price_candidates[record["id"]] = strength
                candidates.setdefault(record["id"], (0.0, record))
    topic_scores = {}
    if dated_issue:
        for question_topic, report_topic, qualifiers in ISSUE_TOPICS:
            if not question_topic.search(question):
                continue
            expected = [report_term for question_term, report_term in qualifiers
                        if question_term.search(question)]
            # A broad demand question can use an explicitly labelled global demand passage.
            broad_demand = bool(re.search(r"спрос\w*\s+на\s+нефть|\boil demand\b", question, re.I))
            if not expected and not broad_demand:
                continue
            for record in records:
                content = record["text"]
                if report_topic.search(content) and all(term.search(content) for term in expected):
                    topic_scores[record["id"]] = 1 + len(expected)
                    candidates.setdefault(record["id"], (0.0, record))
    ranked = sorted(
        candidates.values(),
        key=lambda item: (price_candidates.get(item[1]["id"], 0),
                          topic_scores.get(item[1]["id"], 0), item[0], item[1]["date"]),
        reverse=True,
    )
    items = []
    seen = set()
    for _, payload in ranked:
        if payload["locator"] in seen:
            continue
        seen.add(payload["locator"])
        items.append(Evidence("report", payload["title"], payload["date"],
                              payload["locator"], payload["text"]))
        if len(items) == top_k:
            break
    return Retrieval(tuple(items), bool(items))


class E5:
    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Установите зависимости из requirements.txt.") from error
        self.model = SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu")
        self.size = self.model.get_sentence_embedding_dimension()

    def encode(self, texts, prefix):
        return self.model.encode(
            [f"{prefix}: {text}" for text in texts],
            normalize_embeddings=True,
        ).tolist()


class Qdrant:
    def __init__(self, url=QDRANT_URL):
        self.url = url.rstrip("/")

    def request(self, method, path, body=None, *, missing_ok=False):
        data = json.dumps(body).encode() if body is not None else None
        request = Request(self.url + path, data=data, method=method,
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)["result"]
        except HTTPError as error:
            if missing_ok and error.code == 404:
                return None
            raise RuntimeError(f"Qdrant: HTTP {error.code} ({method} {path}).") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Qdrant недоступен: {self.url}.") from error


class ReportSearch:
    def __init__(self, client, embedder, *, alias="steo", top_k=5, score_threshold=0.76, records=()):
        self.client = client
        self.embedder = embedder
        self.alias = alias
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.records = records

    def dense_hits(self, question, bounds, limit, *, scope_question=None):
        query = {"query": self.embedder.encode([question], "query")[0],
                 "limit": limit, "with_payload": True,
                 "score_threshold": self.score_threshold}
        conditions = []
        if bounds:
            start, end = bounds
            conditions.append({"key": "date", "range": {"gte": start, "lt": end}})
        publishers = requested_publishers(scope_question or question)
        if publishers:
            match = {"value": publishers[0]} if len(publishers) == 1 else {"any": list(publishers)}
            conditions.append({"key": "publisher", "match": match})
        if conditions:
            query["filter"] = {"must": conditions}
        result = self.client.request(
            "POST", f"/collections/{self.alias}/points/query", query, missing_ok=True,
        )
        return (result or {}).get("points", [])

    def search(self, question, *, scope_question=None):
        scope = scope_question or question
        bounds = report_bounds(scope, self.records)
        hits = self.dense_hits(question, bounds, max(20, self.top_k), scope_question=scope)
        return ranked_evidence(question, hits, issue_records(self.records, bounds, requested_publishers(scope)), self.top_k,
                               dated_issue=bounds is not None)


class LocalReportSearch:
    def __init__(self, records, embedder, *, top_k=5, score_threshold=0.76):
        self.records = records
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold

    def search(self, question):
        import numpy as np

        bounds = report_bounds(question, self.records)
        records = issue_records(self.records, bounds, requested_publishers(question))
        if not records:
            return Retrieval((), False)
        vector = self.embedder.encode([question], "query")[0]
        matrix = self.embedder.encode([record["text"] for record in records], "passage")
        scores = np.asarray(matrix) @ np.asarray(vector)
        hits = [
            {"score": float(scores[index]), "payload": records[index]}
            for index in np.argsort(-scores)[:max(20, self.top_k)]
            if scores[index] >= self.score_threshold
        ]
        return ranked_evidence(question, hits, records, self.top_k, dated_issue=bounds is not None)


class LiveReports:
    def __init__(self, url=None):
        self.client = Qdrant(url or os.getenv("QDRANT_URL") or QDRANT_URL)
        self.hybrid_mode = os.getenv("RAG_HYBRID", "0")
        self.rerank_on_retry = self.hybrid_mode == "retry"
        self.embedder = None
        self.searchers = {}
        self.dataset_version = None

    def search(self, question):
        return self._search(question, hybrid=self.hybrid_mode == "1")

    def retry(self, question, *, scope_question=None):
        hybrid = self.hybrid_mode in ("1", "retry")
        if scope_question is None:
            return self._search(question, hybrid=hybrid)
        return self._search(question, hybrid=hybrid, scope_question=scope_question)

    def _search(self, question, *, hybrid, scope_question=None):
        if self.client.request("GET", "/collections/steo", missing_ok=True) is None:
            raise RuntimeError("Индекс STEO отсутствует.")
        try:
            snapshot = DATASET.stat()
            version = (snapshot.st_ino, snapshot.st_mtime_ns, snapshot.st_size)
        except FileNotFoundError:
            version = None
        if self.dataset_version != version:
            self.searchers.clear()
            self.dataset_version = version
        if hybrid and version is None:
            raise RuntimeError("Для BM25 нужен актуальный STEO JSONL.")
        if hybrid not in self.searchers:
            search_type = ReportSearch
            if hybrid:
                from .hybrid import HybridReportSearch

                search_type = HybridReportSearch
            if self.embedder is None:
                self.embedder = E5()
            existing = self.searchers.get(not hybrid)
            if existing is not None:
                records = existing.records
            else:
                records = load_records(DATASET) if version is not None else ()
            self.searchers[hybrid] = search_type(self.client, self.embedder, records=records)
        return self.searchers[hybrid].search(question, scope_question=scope_question)


def report_answer(question, reports):
    question = question.strip()
    if not 1 <= len(question) <= 2000:
        raise ValueError("Введите вопрос длиной от 1 до 2000 символов.")
    result = reports.search(question)
    if not result.sufficient:
        return Answer("В корпусе отчётов недостаточно данных для ответа.", ("reports",))
    return Answer("Найдены выдержки из опубликованных отчётов EIA. Даты и страницы указаны у источников.",
                  ("reports",), result.items)
