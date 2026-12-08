"""Measure page-level Recall@5 on a small, manually labelled STEO benchmark."""
import argparse
import json
from statistics import median
from time import perf_counter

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout", "all"), default="development")
    parser.add_argument("--collection", default="steo")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    embedder = E5()
    embedder.encode(["Brent"], "query")
    search = ReportSearch(Qdrant(), embedder, alias=args.collection, records=load_records(DATASET))
    splits = {"development": CASES, "holdout": HOLDOUT}
    report = {}
    for split, cases in splits.items():
        if args.split not in (split, "all"):
            continue
        rows = []
        for question, issue, page in cases:
            expected = f"https://www.eia.gov/outlooks/steo/archives/{issue}.pdf#page={page}"
            start = perf_counter()
            urls = [evidence.locator for evidence in search.search(question).items]
            elapsed_ms = round((perf_counter() - start) * 1000, 2)
            rank = urls.index(expected) + 1 if expected in urls else None
            rows.append({"question": question, "expected": expected, "rank": rank, "elapsed_ms": elapsed_ms})
        found = sum(row["rank"] is not None for row in rows)
        report[split] = {"found": found, "total": len(rows),
                         "median_ms": round(median(row["elapsed_ms"] for row in rows), 2), "cases": rows}
        if not args.json:
            for row in rows:
                print(f"{row['rank'] or '—'} | {row['expected']} | {row['question']}")
            print(f"{split} Recall@5: {found}/{len(rows)} ({found / len(rows):.1%})")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
