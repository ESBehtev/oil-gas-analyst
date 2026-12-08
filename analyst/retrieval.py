"""Semantic retrieval for published STEO reports."""
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .contracts import Answer, Evidence, Retrieval


MODEL = "intfloat/multilingual-e5-small"
MODEL_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
QDRANT_URL = "http://127.0.0.1:6333"


class E5:
    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Установите зависимости из requirements-rag.txt.") from error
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
    def __init__(self, client, embedder, *, alias="steo", top_k=5, score_threshold=0.76):
        self.client = client
        self.embedder = embedder
        self.alias = alias
        self.top_k = top_k
        self.score_threshold = score_threshold

    def search(self, question):
        result = self.client.request(
            "POST", f"/collections/{self.alias}/points/query",
            {"query": self.embedder.encode([question], "query")[0], "limit": self.top_k,
             "with_payload": True, "score_threshold": self.score_threshold},
            missing_ok=True,
        )
        items = []
        for hit in (result or {}).get("points", []):
            payload = hit["payload"]
            items.append(Evidence("report", payload["title"], payload["date"],
                                  payload["locator"], payload["text"]))
        return Retrieval(tuple(items), bool(items))


def report_answer(question, reports):
    question = question.strip()
    if not 1 <= len(question) <= 2000:
        raise ValueError("Введите вопрос длиной от 1 до 2000 символов.")
    result = reports.search(question)
    if not result.sufficient:
        return Answer("В корпусе отчётов недостаточно данных для ответа.", ("reports",))
    return Answer("Найдены выдержки из опубликованных отчётов EIA. Даты и страницы указаны у источников.",
                  ("reports",), result.items)
