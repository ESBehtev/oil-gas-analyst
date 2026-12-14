"""Measure page-level Recall@5 on a small, manually labelled STEO benchmark."""
import argparse
import json
import os
from pathlib import Path
import sys
from statistics import median, quantiles
from time import perf_counter

from analyst.snapshot import active_collection, snapshot_bytes
from analyst.retrieval import DATASET, E5, Qdrant, ReportSearch, load_records


CASES = (
    ("Какой прогноз цены Brent EIA опубликовало в январе 2024 года?", "jan24", 3),
    ("Как изменился прогноз цены Brent по сравнению с предыдущим выпуском в отчёте за июнь 2024 года?", "jun24", 4),
    ("Что в выпуске за декабрь 2026 года сказано о прогнозе экспорта СПГ и новых терминалах?", "dec26", 4),
    ("Какой объём добычи сырой нефти в США на 2025 год приведён в январском выпуске 2024 года?", "jan24", 3),
    ("Какую долю выработки электроэнергии из возобновляемых источников ожидали в отчёте за июнь 2024 года?", "jun24", 3),
    ("Что в отчёте за декабрь 2026 года сказано о мировом предложении нефти и цене Brent?", "dec26", 3),
)

HOLDOUT = (
    ("Почему EIA ожидало снижения розничных цен на бензин в отчёте за январь 2024 года?", "jan24", 4),
    ("Какой регион обеспечивал почти половину добычи нефти США в отчёте за июнь 2024 года?", "jun24", 3),
    ("Что в отчёте за октябрь 2026 года сказано о расходах домохозяйств США на печное топливо?", "oct26", 3),
    ("До какого уровня упали коммерческие запасы сырой нефти США в отчёте за ноябрь 2026 года?", "nov26", 3),
    ("Какую цену газа Henry Hub EIA ожидало с ноября по март в отчёте за ноябрь 2026 года?", "nov26", 4),
    ("Какую оптовую цену электроэнергии на зиму EIA ожидало в отчёте за декабрь 2026 года?", "dec26", 4),
)


FRESH = (
    ("Какой максимум спотовой цены Henry Hub 12 января описан в STEO за февраль 2024 года?", "feb24", 4),
    ("Почему EIA понизило прогноз роста мировой добычи нефти в отчёте за март 2024 года?", "mar24", 3),
    ("Какой объём экспорта СПГ из США на 2026 год был в отчёте за февраль 2025 года?", "feb25", 3),
    ("Чем EIA объясняло рост потребления электричества в коммерческом секторе в STEO за март 2025 года?", "mar25", 4),
    ("Какую розничную цену бензина в США на третий квартал EIA ожидало в отчёте за июль 2026 года?", "jul26", 4),
    ("Какую долю солнечной генерации в США на 2027 год ожидали в отчёте за август 2026 года?", "aug26", 3),
)


def progress(message):
    print(message, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout", "fresh", "benchmark100", "all"), default="development")
    parser.add_argument("--collection", default="steo")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--mode", choices=("baseline", "rrf", "hybrid"), default="baseline")
    parser.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL"))
    args = parser.parse_args()
    progress("Загрузка и прогрев E5…")
    embedder = E5()
    embedder.encode(["Brent"], "query")
    search_type = ReportSearch
    search_options = {}
    if args.mode != "baseline":
        from analyst.hybrid import HybridReportSearch, local_reranker

        if args.mode == "hybrid":
            progress("Загрузка и прогрев реранкера…")
            local_reranker().predict([("Brent", "Brent crude oil prices")], show_progress_bar=False)
        else:
            search_options["reranker"] = None
        search_type = HybridReportSearch
    client = Qdrant(args.qdrant_url) if args.qdrant_url else Qdrant()
    progress("Чтение корпуса STEO…")
    name = active_collection(client) if args.collection == "steo" else args.collection
    records = ([json.loads(line) for line in snapshot_bytes(DATASET, name).splitlines() if line.strip()]
               if args.collection == "steo" else load_records(DATASET))
    search = search_type(client, embedder, alias=name, records=records,
                         **search_options)
    if args.mode != "baseline":
        progress("Построение индекса BM25…")
        search.lexical
    splits = {"development": CASES, "holdout": HOLDOUT, "fresh": FRESH}
    if args.split == "benchmark100":
        dataset = Path(__file__).with_name("steo_benchmark_100.json")
        cases = json.loads(dataset.read_text(encoding="utf-8"))
        splits = {"benchmark100": [(row["question"], row["issue"], row["page"]) for row in cases]}
    report = {}
    for split, cases in splits.items():
        if args.split not in (split, "all"):
            continue
        rows = []
        for number, (question, issue, page) in enumerate(cases, 1):
            progress(f"{split} {number}/{len(cases)} · {issue}…")
            expected = f"https://www.eia.gov/outlooks/steo/archives/{issue}.pdf#page={page}"
            start = perf_counter()
            urls = [evidence.locator for evidence in search.search(question).items]
            elapsed_ms = round((perf_counter() - start) * 1000, 2)
            rank = urls.index(expected) + 1 if expected in urls else None
            rows.append({"question": question, "expected": expected, "rank": rank, "elapsed_ms": elapsed_ms})
        found = sum(row["rank"] is not None for row in rows)
        elapsed = [row["elapsed_ms"] for row in rows]
        report[split] = {"mode": args.mode, "found": found, "total": len(rows),
                         "top1": sum(row["rank"] == 1 for row in rows),
                         "mrr_at_5": round(sum(1 / row["rank"] for row in rows if row["rank"]) / len(rows), 4),
                         "median_ms": round(median(elapsed), 2),
                         "p95_ms": round(quantiles(elapsed, n=20, method="inclusive")[-1], 2),
                         "cases": rows}
        if not args.json:
            for row in rows:
                print(f"{row['rank'] or '—'} | {row['expected']} | {row['question']}")
            print(f"{split} Recall@5: {found}/{len(rows)} ({found / len(rows):.1%})")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
