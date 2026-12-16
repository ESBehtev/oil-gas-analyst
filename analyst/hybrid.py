"""Hybrid retrieval over the STEO corpus and a local multilingual cross-encoder."""
from array import array
from collections import Counter, defaultdict
from functools import cached_property, lru_cache
from heapq import nlargest
from math import log1p
import re

from .contracts import Evidence, Retrieval
from .retrieval import ReportSearch, report_bounds, requested_publishers, evidence_key, issue_date_range, issue_month
from .telemetry import observation, update


RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANKER_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
CANDIDATES = 30
RERANK_LIMIT = 20
RRF_K = 60
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
STOP_WORDS = set("a an and are as at by for from in is it of on or that the to us was were with".split())
ENERGY_TERMS = (
    (r"\bспг\b", "lng"),
    (r"бензин\w*", "gasoline"),
    (r"розничн\w*", "retail"),
    (r"добыч\w*", "production"),
    (r"сыр\w* нефт\w*", "crude oil"),
    (r"печн\w* топлив\w*", "heating oil"),
    (r"домохозяйств\w*", "households"),
    (r"запас\w*", "inventories stocks"),
    (r"электроэнерги\w*", "electricity"),
    (r"оптов\w*", "wholesale"),
    (r"зим\w*", "winter"),
    (r"экспорт\w*", "exports"),
    (r"терминал\w*", "terminals facilities"),
    (r"возобновляем\w*|\bвиэ\b", "renewables"),
)


def tokens(text):
    return {word for word in WORD.findall(text.lower()) if word not in STOP_WORDS}


class BM25:
    def __init__(self, records):
        self.records = records
        self.postings = defaultdict(lambda: array("I"))
        self.lengths = array("I")
        for index, record in enumerate(records):
            counts = Counter(word for word in WORD.findall(record["text"].lower())
                             if word not in STOP_WORDS)
            self.lengths.append(counts.total())
            for word, frequency in counts.items():
                self.postings[word].extend((index, frequency))
        self.average_length = (sum(self.lengths) / len(records) if records else 0) or 1

    def search(self, question, bounds, limit, *, scope_question=None):
        publishers = requested_publishers(scope_question or question)
        terms = tokens(question)
        for pattern, expansion in ENERGY_TERMS:
            if re.search(pattern, question, re.I):
                terms.update(expansion.split())
        scores = defaultdict(float)
        for term in sorted(terms):
            postings = self.postings.get(term)
            if not postings:
                continue
            frequency = len(postings) // 2
            weight = log1p((len(self.records) - frequency + 0.5) / (frequency + 0.5))
            entries = iter(postings)
            for index, count in zip(entries, entries):
                if bounds and not bounds[0] <= self.records[index]["date"] < bounds[1]:
                    continue
                if publishers and self.records[index].get("publisher") not in publishers:
                    continue
                norm = 1.2 * (0.25 + 0.75 * self.lengths[index] / self.average_length)
                scores[index] += weight * 2.2 * count / (count + norm)
        return [self.records[index] for index in nlargest(limit, scores, key=scores.get)]


@lru_cache(maxsize=1)
def local_reranker():
    from sentence_transformers import CrossEncoder

    import sys
    from copy import deepcopy

    model = CrossEncoder(RERANKER, revision=RERANKER_REVISION, device="cpu",
                        max_length=512, automodel_args={"use_safetensors": True})
    if sys.platform == "darwin":
        # Avoid SIGBUS on memory-mapped classifier weights on Apple Silicon.
        model.model.classifier = deepcopy(model.model.classifier)
    return model


def rerank(question, records):
    return local_reranker().predict([(question, record["text"]) for record in records],
                                    batch_size=16, show_progress_bar=False)


class HybridReportSearch(ReportSearch):
    def __init__(self, client, embedder, *, reranker=rerank, **kwargs):
        super().__init__(client, embedder, **kwargs)
        self.reranker = reranker

    @cached_property
    def lexical(self):
        return BM25(self.records)

    def _one(self, question, scope):
        bounds = report_bounds(scope, self.records)
        limit = max(CANDIDATES, self.top_k)
        with observation("report-dense") as span:
            dense = [hit["payload"] for hit in self.dense_hits(question, bounds, limit, scope_question=scope)]
            update(span, metadata={"candidates": len(dense)})
        with observation("report-bm25") as span:
            lexical = self.lexical.search(question, bounds, limit, scope_question=scope)
            update(span, metadata={"candidates": len(lexical)})
        candidates = {}
        scores = defaultdict(float)
        explicit = issue_date_range(scope)
        for ranking in (dense, lexical):
            for rank, record in enumerate(ranking, 1):
                if explicit and issue_month(record) != explicit[0][:7]:
                    continue
                key = record["id"]
                candidates.setdefault(key, record)
                scores[key] += 1 / (RRF_K + rank)

        pool = []
        pages = Counter()
        for key in sorted(scores, key=scores.get, reverse=True):
            record = candidates[key]
            if pages[evidence_key(record)] == 2:
                continue
            pool.append(record)
            pages[evidence_key(record)] += 1
            if len(pool) == max(RERANK_LIMIT, self.top_k):
                break
        if not pool:
            return Retrieval((), False)

        ranked = pool
        if self.reranker is not None:
            with observation("report-rerank", metadata={"model": RERANKER, "candidates": len(pool)}):
                scored = zip(self.reranker(question, pool), pool, strict=True)
                ranked = [record for _, record in sorted(scored, key=lambda pair: pair[0], reverse=True)]
        seen = set()
        evidence = []
        for record in ranked:
            if evidence_key(record) in seen:
                continue
            seen.add(evidence_key(record))
            evidence.append(Evidence("report", record["title"], record["date"],
                                     record["locator"], record["text"]))
            if len(evidence) == self.top_k:
                break
        return Retrieval(tuple(evidence), bool(evidence))
