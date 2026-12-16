"""Semantic retrieval for published STEO reports."""
import json
from itertools import zip_longest
from threading import RLock
from datetime import date, timedelta
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .comparison import metric, prioritize
from .contracts import Answer, Evidence, Retrieval


from .snapshot import MODEL, MODEL_REVISION, active_collection, snapshot_bytes
from .settings import number, remaining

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


LABELS = dict(zip((p for _, p in PUBLISHERS), ("EIA", "OPEC", "IEA")))
REPORT_NAME = r"(?:отч[её]т\w*|обзор\w*|выпуск\w*)"


def requested_publishers(question):
    found = tuple(p for pattern,p in PUBLISHERS if re.search(pattern,question,re.I))
    if len(found) < 2:
        return found
    # In "что пишет EIA об ОПЕК+" only EIA is the author.
    named = tuple(p for pattern,p in PUBLISHERS if re.search(
        rf"{REPORT_NAME}\s+(?:{pattern})|(?:{pattern})\s+(?:пишет|сообщ|оцени|прогнозир)|"
        + (r"\bsteo\b",r"\bmomr\b",r"\bomr\b")[list(LABELS).index(p)],question,re.I))
    if len(named) == 1 and not re.search(
            r"\b(?:и|с|против|vs)\s+(?:отч[её]т\w*\s+)?(?:eia|opec|iea|опек|мэа)\b", question,re.I):
        return named
    return found


PAIR = re.compile(
    rf"\b({MONTH_ADJECTIVE})(?:ь?ск)(?:им|ом|ий|ого|их)\s+(?:и|с)\s+"
    rf"({MONTH_ADJECTIVE})(?:ь?ск)(?:им|ом|ий|ого|их)\s+{REPORT_NAME}"
    r"(?:\s+(?:EIA|OPEC|IEA|ОПЕК|МЭА))?\s+(?:за\s+)?([1-9]\d{3})\b", re.I)
PAIR_NAMES = re.compile(
    rf"(?:{REPORT_NAME}|STEO|MOMR|OMR)(?:\s+(?:EIA|OPEC|IEA|ОПЕК|МЭА))?"
    rf"\s+за\s+({MONTH_NAME})\s+и\s+({MONTH_NAME})\s+([1-9]\d{{3}})\b", re.I)


def search_scopes(question):
    publishers = requested_publishers(question)
    dates = list(ISSUE_MONTH.finditer(question))
    if len(publishers) < 2:
        pair = PAIR.search(question) or PAIR_NAMES.search(question)
        if pair:
            label = LABELS[publishers[0]] if publishers else ""
            names = "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split()
            months = [next(month for month, stem in zip(names, MONTH_STEMS) if name.lower().startswith(stem))
                      for name in pair.groups()[:2]]
            issues = [f"отчёт за {month} {pair[3]} {label}".strip() for month in months]
            return list(dict.fromkeys(issues))
        # Keep the query intact for embedding, but filter each issue separately.
        # "STEO за январь 2024 и за март 2024" names the publication only once.
        if not dates:
            return [question]
        label = LABELS[publishers[0]] if publishers else ""
        issues = [m[0] for m in dates]
        if len(dates) == 1:
            second = re.match(
                rf"(?:\s+года?)?\s+(?:и|с)\s+(?:за\s+)?({MONTH_NAME})\s+([1-9]\d{{3}})\b",
                question[dates[0].end():], re.I,
            )
            if not second:
                return [question]
            issues.append(f"отчёт за {second[1]} {second[2]}")
        distinct = {issue_date_range(issue): f"{issue} {label}".strip() for issue in issues}
        return list(distinct.values())
    scopes = []
    for publisher in publishers:
        label = LABELS[publisher]
        if len(dates) > 1:
            dated = next((m[0] for m in dates if publisher in requested_publishers(m[0])), None)
            if dated:
                scopes.append(dated)
                continue
        scope = question
        for pattern, name in PUBLISHERS:
            if name != publisher:
                scope = re.sub(pattern, "", scope, flags=re.I)
        scopes.append(scope + " " + label)
    return scopes


def rewrite_comparison(query, scope):
    """Keep retrieval focused on one issue. The original question goes to synthesis."""
    publishers = requested_publishers(scope)
    label = LABELS[publishers[0]] if len(publishers) == 1 else ""
    bounds = issue_date_range(scope)
    period = bounds[0][:7] if bounds else ""
    key = metric(query)
    if key:
        kind, year = key
        if kind == "brent":
            topic = "Brent crude oil spot price annual average forecast dollars per barrel"
            if re.search(r"почему|объясн|причин|изменил", query, re.I):
                topic += " price outlook market drivers inventories supply and demand"
        elif label == "EIA":
            topic = "global liquid fuels consumption annual change million b/d"
        else:
            topic = "world oil demand growth forecast mb/d"
        return " ".join(f"{label} {period} {topic} {year}".split())
    focused = query
    for pattern, publisher in PUBLISHERS:
        if publisher not in publishers:
            focused = re.sub(pattern, "", focused, flags=re.I)
    if period:
        for pattern in (PAIR, PAIR_NAMES, ISSUE_MONTH):
            focused = pattern.sub(" ", focused)
    return " ".join(f"{label} {period} {focused}".split())


def combine_results(results, limit):
    rows = zip_longest(*(r.items for r in results))
    items = tuple(item for row in rows for item in row if item is not None)[:limit]
    return Retrieval(items, bool(items))


def evidence_key(payload):
    return payload["id"] if payload["id"].startswith("iea-highlights:") else payload["locator"]


def issue_month(record):
    match = re.search(r"Short-Term Energy Outlook — (\d{4}-\d{2})", record.get("title",""))
    return record.get("issue_month") or (match[1] if match else record["date"][:7])


def demand_query(question):
    if (re.search(r"\bспрос\w*\b",question,re.I) and not re.search(
            r"спрос\w*\s+на|газ|угл|электр|спг|бензин|топлив|дизел",question,re.I)):
        return re.sub(r"\bспрос\w*\b",lambda m:m[0]+" на нефть",question,count=1,flags=re.I)
    return question


def requested_publisher(question):
    publishers = requested_publishers(question)
    return publishers[0] if len(publishers) == 1 else None


def report_bounds(question, records):
    """Resolve an explicit issue or the latest indexed issue for one publisher."""
    explicit = issue_date_range(question)
    if explicit:
        # Some issues came out in the preceding month. Qdrant stores the publication date.
        publishers = requested_publishers(question)
        if publishers == (PUBLISHERS[0][1],):
            for row in records:
                if (row.get("publisher") in publishers and row["date"][:7] != explicit[0][:7]
                        and issue_month(row) == explicit[0][:7]):
                    published = date.fromisoformat(row["date"])
                    return row["date"], (published + timedelta(days=1)).isoformat()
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
        # Keep the actual forecast ahead of contents, author lists and chapter headings.
        if re.search(r"рынк\w* нефт|спрос\w* на нефть|oil demand|oil market", question, re.I):
            for record in records:
                content = record["text"]
                if re.search(r"(?:world|global) (?:oil demand|liquid fuels consumption).{0,150}"
                             r"\d\s*(?:mb/d|million (?:b/d|barrels))",content,re.I):
                    topic_scores[record["id"]] = 4
                    candidates.setdefault(record["id"], (0.0, record))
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
                    topic_scores[record["id"]] = max(topic_scores.get(record["id"], 0), 1 + len(expected))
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
        if re.search(r"^Table of Contents|Contributors to the OPEC MOMR|Organization of the Petroleum Exporting Countries.{0,50}Feature article", payload["text"], re.I):
            continue
        if evidence_key(payload) in seen:
            continue
        seen.add(evidence_key(payload))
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
            with urlopen(request, timeout=remaining(30)) as response:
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
        query = demand_query(question)
        scopes = search_scopes(scope)
        if len(scopes) == 1:
            return self._one(query, scopes[0])
        key = metric(scope)
        results = []
        for part in scopes:
            focused = rewrite_comparison(query, part)
            result = self._one(focused, part)
            bounds = report_bounds(part, self.records)
            if key and bounds:
                rows = issue_records(self.records, bounds, requested_publishers(part))
                explicit = issue_date_range(part)
                if explicit:
                    rows = [r for r in rows if issue_month(r) == explicit[0][:7]]
                result = prioritize(key, rows, result, self.top_k)
            results.append(result)
        return combine_results(results, self.top_k)

    def _one(self, question, scope):
        bounds = report_bounds(scope, self.records)
        publishers = requested_publishers(scope)
        hits = self.dense_hits(question, bounds, max(20, self.top_k), scope_question=scope)
        hits = [h for h in hits if issue_records([h["payload"]], bounds, publishers)]
        records = issue_records(self.records, bounds, publishers)
        if explicit := issue_date_range(scope):
            records = [r for r in records if issue_month(r) == explicit[0][:7]]
            hits = [h for h in hits if issue_month(h["payload"]) == explicit[0][:7]]
        return ranked_evidence(question, hits, records, self.top_k, dated_issue=bounds is not None)


class LocalReportSearch:
    def __init__(self, records, embedder, *, top_k=5, score_threshold=0.76):
        self.records = records
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold

    def search(self, question):
        return combine_results([self._one(demand_query(question), part)
                                for part in search_scopes(question)], self.top_k)

    def _one(self, question, scope):
        import numpy as np

        bounds = report_bounds(scope, self.records)
        records = issue_records(self.records, bounds, requested_publishers(scope))
        if explicit := issue_date_range(scope):
            records = [r for r in records if issue_month(r) == explicit[0][:7]]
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
        self.hybrid_mode = os.getenv("RAG_HYBRID", "1")
        self.rerank_on_retry = self.hybrid_mode == "retry"
        self.embedder = None
        self.searchers = {}
        self.dataset_version = None
        self.lock = RLock()

    def search(self, question):
        return self._search(question, hybrid=self.hybrid_mode == "1")

    def retry(self, question, *, scope_question=None):
        hybrid = self.hybrid_mode in ("1", "retry")
        if scope_question is None:
            return self._search(question, hybrid=hybrid)
        return self._search(question, hybrid=hybrid, scope_question=scope_question)

    def snapshot(self):
        with self.lock:
            name = active_collection(self.client)
            if self.dataset_version != name:
                raw = snapshot_bytes(DATASET, name)
                records = [json.loads(line) for line in raw.splitlines() if line.strip()]
                self.records = records
                self.searchers.clear()
                self.dataset_version = name
            return self.records

    def _search(self, question, *, hybrid, scope_question=None):
        with self.lock:
            self.snapshot()
            from .price_tables import lookup_opec
            structured = lookup_opec(scope_question or question, self.records, DATASET.parents[2] / "reports")
            if structured is not None:
                return structured
            return self._cached_search(question, hybrid, scope_question)

    def _cached_search(self, question, hybrid, scope_question):
        if hybrid not in self.searchers:
            search_type = ReportSearch
            if hybrid:
                from .hybrid import HybridReportSearch

                search_type = HybridReportSearch
            if self.embedder is None:
                self.embedder = E5()
            self.searchers[hybrid] = search_type(
                self.client, self.embedder, alias=self.dataset_version, records=self.records,
                top_k=number("RAG_TOP_K", 5, 1, 10),
                score_threshold=number("RAG_SCORE_THRESHOLD", 0.76, 0.0, 1.0))
        return self.searchers[hybrid].search(question, scope_question=scope_question)


def report_answer(question, reports):
    question = question.strip()
    if not 1 <= len(question) <= 2000:
        raise ValueError("Введите вопрос длиной от 1 до 2000 символов.")
    result = reports.search(question)
    if not result.sufficient:
        return Answer("В корпусе отчётов недостаточно данных для ответа.", ("reports",))
    return Answer("Найдены выдержки из отраслевых отчётов. Даты и страницы указаны у источников.",
                  ("reports",), result.items)
