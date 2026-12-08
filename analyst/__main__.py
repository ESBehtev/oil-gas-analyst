import argparse
import json
from dataclasses import asdict

from .demo import QUESTIONS, run_demo
from .retrieval import E5, QDRANT_URL, Qdrant, ReportSearch, report_answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Синтетическая демонстрация без API и рыночных данных.")
    parser.add_argument("question", nargs="?", help="Без аргументов выполняются пять сценариев.")
    parser.add_argument("--rag", action="store_true", help="Поиск и выдержки из реальных отчётов EIA.")
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    args = parser.parse_args()
    if args.rag:
        if args.question is None or not 1 <= len(args.question.strip()) <= 2000:
            parser.error("--rag требует вопрос длиной от 1 до 2000 символов.")
        try:
            client = Qdrant(args.qdrant_url)
            if client.request("GET", "/collections/steo", missing_ok=True) is None:
                parser.exit(1, "Индекс STEO отсутствует. Запустите python -m scripts.index_reports.\n")
            result = report_answer(args.question, ReportSearch(client, E5()))
        except (OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps({"mode": "rag", "question": args.question, **asdict(result)}, ensure_ascii=False))
        return
    for question in QUESTIONS if args.question is None else (args.question,):
        try:
            result = run_demo(question)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps({"mode": "synthetic", "question": question, **asdict(result)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
