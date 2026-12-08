"""Semantic retrieval for published STEO reports."""
import json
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


def load_records(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def price_evidence(question, text):
    benchmark = BENCHMARK.search(question)
    if not benchmark or not PRICE_TOPIC.search(question):
        return 0
    name = re.escape(benchmark[0])
    pattern = rf"\b{name}\b(?:\s+(?:crude|oil|spot)){{0,3}}\s+prices?\b"
    for mention in re.finditer(pattern, text, re.IGNORECASE):
        tail = text[mention.end():mention.end() + 140]
        if PRICE_TABLE.match(tail):
            return 2
        value = PRICE_VALUE.search(tail)
        if value and not SOURCE_NOTE.search(tail[:value.start()]):
            return 1
    return 0


def ranked_evidence(question, hits, records, top_k):
    candidates = {hit["payload"]["id"]: (hit["score"], hit["payload"]) for hit in hits}
    price_candidates = {}
    if BENCHMARK.search(question) and PRICE_TOPIC.search(question):
        for record in records:
            strength = price_evidence(question, record["text"])
            if strength:
                price_candidates[record["id"]] = strength
                candidates.setdefault(record["id"], (0.0, record))
    ranked = sorted(
        candidates.values(),
        key=lambda item: (price_candidates.get(item[1]["id"], 0), item[0], item[1]["date"]),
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

    def search(self, question):
        result = self.client.request(
            "POST", f"/collections/{self.alias}/points/query",
            {"query": self.embedder.encode([question], "query")[0], "limit": max(20, self.top_k),
             "with_payload": True, "score_threshold": self.score_threshold},
            missing_ok=True,
        )
        hits = (result or {}).get("points", [])
        return ranked_evidence(question, hits, self.records, self.top_k)


class LocalReportSearch:
    def __init__(self, records, embedder, *, top_k=5, score_threshold=0.76):
        self.records = records
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold

    def search(self, question):
        import numpy as np

        if not self.records:
            return Retrieval((), False)
        vector = self.embedder.encode([question], "query")[0]
        matrix = self.embedder.encode([record["text"] for record in self.records], "passage")
        scores = np.asarray(matrix) @ np.asarray(vector)
        hits = [
            {"score": float(scores[index]), "payload": self.records[index]}
            for index in np.argsort(-scores)[:max(20, self.top_k)]
            if scores[index] >= self.score_threshold
        ]
        return ranked_evidence(question, hits, self.records, self.top_k)


def report_answer(question, reports):
    question = question.strip()
    if not 1 <= len(question) <= 2000:
        raise ValueError("Введите вопрос длиной от 1 до 2000 символов.")
    result = reports.search(question)
    if not result.sufficient:
        return Answer("В корпусе отчётов недостаточно данных для ответа.", ("reports",))
    return Answer("Найдены выдержки из опубликованных отчётов EIA. Даты и страницы указаны у источников.",
                  ("reports",), result.items)
