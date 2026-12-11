"""Run short multi-turn scenarios against the configured graph without sending messages."""
import json
import os
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic

from analyst.agent import LiveReports, build_agent, configured_model, run_agent
from analyst.telegram_bot import REPORTS_EXPLANATION, next_context, resolve_followup, rewrite_followup
from analyst.web import EnergyWebSearch


DIALOGUES = (
    ("help_reports", ("что ты умеешь?", "что вообще за отчеты эти, я не понимаю?")),
    ("price_followup", ("Сколько стоит Brent сейчас?", "А какая цена была в январском отчёте EIA за 2024 год?")),
    ("forecast_explain", ("Спрогнозируй Brent на 2 месяца", "Как ты это посчитал?")),
    ("topic_change", ("Что такое Brent?", "Как приготовить рис?")),
    ("reports_referential", ("Что IEA сообщала о мировой добыче нефти в обзоре за январь 2025 года?", "А что они прогнозировали на следующий год?")),
    ("how_extract", ("Объясни простыми словами как добывают нефть",)),
    ("up_down", ("Чем отличаются upstream и downstream в нефтегазе?",)),
    ("pricing", ("Почему цена нефти зависит от спроса и предложения?",)),
    ("refining", ("Объясни как работает нефтепереработка",)),
)


def main():
    model = configured_model()
    graph = build_agent(LiveReports(), model, web=EnergyWebSearch())
    header = {"type": "run", "time_utc": datetime.now(timezone.utc).isoformat(),
              "model": os.getenv("LLM_MODEL"), "files": {p: sha256(Path(p).read_bytes()).hexdigest()
                  for p in ("analyst/agent.py", "analyst/telegram_bot.py", "analyst/retrieval.py")}}
    print(json.dumps(header, ensure_ascii=False), flush=True)
    for name, questions in DIALOGUES:
        context = None
        for index, question in enumerate(questions, 1):
            started = monotonic()
            try:
                resolved, immediate = resolve_followup(question, context)
                if immediate is None and resolved == question:
                    resolved = rewrite_followup(question, context, model)
                answer = immediate or run_agent(resolved, graph, channel="benchmark")
                if immediate is None or immediate.message == REPORTS_EXPLANATION:
                    context = next_context(resolved, answer)
                row = {"type": "turn", "dialogue": name, "turn": index, "question": question,
                       "resolved": resolved, "answer": answer.message, "steps": list(answer.steps),
                       "forecast": answer.forecast,
                       "evidence": [{"title": e.title, "date": e.date, "locator": e.locator,
                                     "excerpt": e.excerpt} for e in answer.evidence],
                       "elapsed_seconds": round(monotonic() - started, 2)}
            except Exception as error:
                row = {"type": "turn", "dialogue": name, "turn": index, "question": question,
                       "error_type": type(error).__name__}
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
