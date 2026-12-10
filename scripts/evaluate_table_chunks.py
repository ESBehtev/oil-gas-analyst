"""Compare STEO overview table chunks in memory using a read-only Qdrant snapshot."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter

import numpy as np
from pypdf import PdfReader

from analyst.retrieval import E5, Qdrant, issue_date_range, ranked_evidence
from analyst.steo_tables import table_chunks


ROOT = Path(__file__).resolve().parents[1]


def read_issue(client, collection, bounds):
    start, end = bounds
    body = {"filter": {"must": [{"key": "date", "range": {"gte": start, "lt": end}}]},
            "limit": 256, "with_payload": True, "with_vector": True}
    points = []
    while True:
        response = client.request("POST", f"/collections/{collection}/points/scroll", body)
        points.extend(response["points"])
        if response["next_page_offset"] is None:
            break
        body["offset"] = response["next_page_offset"]
    if not points or any(not p.get("vector") for p in points):
        raise ValueError(f"Missing indexed points or vectors for {start}")
    return [point["payload"] for point in points], np.asarray([point["vector"] for point in points])


def search(question, records, vectors, query):
    scores = vectors @ query
    order = np.argsort(-scores, kind="stable")[:20]
    hits = [{"payload": records[i], "score": float(scores[i])} for i in order if scores[i] >= 0.76]
    return ranked_evidence(question, hits, records, 5, dated_issue=True).items


def main():
    cases = json.loads((ROOT / "scripts/steo_benchmark_100.json").read_text())
    groups = defaultdict(list)
    for case in cases:
        bounds = issue_date_range(case["question"])
        if bounds is None:
            raise ValueError(f"No issue bounds: {case['question']}")
        groups[bounds].append(case)

    client = Qdrant()
    collection = next(row["collection_name"] for row in client.request("GET", "/aliases")["aliases"]
                      if row["alias_name"] == "steo")
    started = perf_counter()
    embedder = E5()
    prepared = []
    added = 0
    row_embedding_seconds = 0.0
    for bounds, issue_cases in groups.items():
        records, vectors = read_issue(client, collection, bounds)
        page_record = min((record for record in records if record["page"] == 3),
                          key=lambda record: int(record["id"].rsplit(":", 1)[-1]))
        month = bounds[0][:7]
        pdf = ROOT / f"data/reports/eia-steo-{month}.pdf"
        if sha256(pdf.read_bytes()).hexdigest() != page_record["sha256"]:
            raise ValueError(f"Local PDF differs from the indexed snapshot for {month}")
        rows = table_chunks(PdfReader(pdf).pages[2].extract_text(), page_record)
        if any(case["kind"] == "table" for case in issue_cases) and not rows:
            raise ValueError(f"No table for annotated issue {month}")
        if rows:
            encoding_started = perf_counter()
            row_vectors = embedder.encode([row["text"] for row in rows], "passage")
            row_embedding_seconds += perf_counter() - encoding_started
            augmented = np.concatenate((vectors, row_vectors))
        else:
            augmented = vectors
        added += len(rows)
        prepared.append((issue_cases, records, vectors, rows, augmented))

    preparation_seconds = perf_counter() - started
    report = []
    for issue_cases, records, vectors, rows, augmented in prepared:
        queries = embedder.encode([case["question"] for case in issue_cases], "query")
        for case, query in zip(issue_cases, queries, strict=True):
            target = f"https://www.eia.gov/outlooks/steo/archives/{case['issue']}.pdf#page={case['page']}"
            result = {**case}
            for name, corpus, matrix in (("baseline", records, vectors),
                                          ("table_rows", records + rows, augmented)):
                search_started = perf_counter()
                hits = search(case["question"], corpus, matrix, query)
                elapsed_ms = (perf_counter() - search_started) * 1000
                match = next(((i, hit) for i, hit in enumerate(hits, 1) if hit.locator == target), None)
                anchor = case["anchor"].casefold()
                excerpt = match[1].excerpt if match else ""
                if anchor == "generation natural gas":
                    anchor_found = (anchor in excerpt.casefold() or
                                    "generation from natural gas" in excerpt.casefold())
                else:
                    anchor_found = bool(re.search(rf"\b{re.escape(anchor)}\b", excerpt.casefold()))
                result[name] = {
                    "rank": match[0] if match else None,
                    "anchor_in_excerpt": anchor_found,
                    "structured_row_hit": anchor_found and any(
                        excerpt == row["text"] and row["locator"] == target for row in rows
                    ),
                    "search_ms": round(elapsed_ms, 3),
                    "excerpt": match[1].excerpt if match else None,
                }
            report.append(result)
    summary = {}
    for mode in ("baseline", "table_rows"):
        summary[mode] = {}
        for kind in ("all", "table", "narrative", "detail"):
            values = [case[mode] for case in report if kind in ("all", case["kind"])]
            summary[mode][kind] = {
                "page_hits": sum(value["rank"] is not None for value in values),
                "anchor_hits": sum(value["anchor_in_excerpt"] for value in values),
                "structured_row_hits": sum(value["structured_row_hit"] for value in values),
                "mrr_at_5": round(sum(1 / value["rank"] for value in values if value["rank"]) / len(values), 4),
                "median_search_ms": round(median(value["search_ms"] for value in values), 3),
                "total": len(values),
            }
    print(json.dumps({"collection": collection, "added_chunks": added, "summary": summary,
                      "row_embedding_seconds": round(row_embedding_seconds, 2),
                      "preparation_seconds": round(preparation_seconds, 2), "cases": report},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
