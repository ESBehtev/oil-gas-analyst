import argparse
import json
import logging
from dataclasses import asdict

from .demo import QUESTIONS, run_demo
from .retrieval import DATASET, E5, LocalReportSearch, QDRANT_URL, Qdrant, ReportSearch, load_records, report_answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Синтетическая демонстрация без API и рыночных данных.")
    parser.add_argument("question", nargs="?", help="Без аргументов выполняются пять сценариев.")
    parser.add_argument("--rag", action="store_true", help="Поиск и выдержки из реальных отчётов EIA.")
    parser.add_argument("--agent", action="store_true", help="Запустить граф аналитика.")
    parser.add_argument("--qdrant-url")
    parser.add_argument("--local", action="store_true", help="Искать по локальному JSONL без Qdrant.")
    args = parser.parse_args()
    if args.agent:
        if args.rag or args.local or args.question is None:
            parser.error("--agent требует вопрос и используется отдельно от --rag и --local.")
        from .agent import LiveReports, build_agent, configured_model, run_agent
        from .web import EnergyWebSearch

        logging.basicConfig(format="%(levelname)s %(name)s %(message)s")
        logging.getLogger("analyst.agent").setLevel(logging.INFO)
        try:
            model = configured_model()
            result = run_agent(args.question, build_agent(LiveReports(args.qdrant_url), model, web=EnergyWebSearch()))
        except ValueError as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps({"mode": "agent", **asdict(result)}, ensure_ascii=False))
        return
    if args.local and not args.rag:
        parser.error("--local используется вместе с --rag.")
    if args.rag:
        if args.question is None or not 1 <= len(args.question.strip()) <= 2000:
            parser.error("--rag требует вопрос длиной от 1 до 2000 символов.")
        try:
            if args.local:
                reports = LocalReportSearch(load_records(DATASET), E5())
            else:
                client = Qdrant(args.qdrant_url or QDRANT_URL)
                if client.request("GET", "/collections/steo", missing_ok=True) is None:
                    parser.exit(1, "Индекс STEO отсутствует. Запустите python -m scripts.index_reports.\n")
                records = load_records(DATASET) if DATASET.exists() else ()
                reports = ReportSearch(client, E5(), records=records)
            result = report_answer(args.question, reports)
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
