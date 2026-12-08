import argparse
import json
from dataclasses import asdict

from .demo import QUESTIONS, run_demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Синтетическая демонстрация без API и рыночных данных.")
    parser.add_argument("question", nargs="?", help="Без аргументов выполняются пять сценариев.")
    args = parser.parse_args()
    for question in QUESTIONS if args.question is None else (args.question,):
        try:
            result = run_demo(question)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps({"mode": "synthetic", "question": question, **asdict(result)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
