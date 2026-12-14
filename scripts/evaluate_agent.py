"""Run a fixed, diverse live-agent acceptance set and emit one JSON object per line.

Routing and structural checks are automatic; factual accuracy requires human review.
This program makes real model and web requests. Run it in the configured agent container.
"""
import json
import os
import re
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from analyst.agent import LiveReports, build_agent, configured_model, run_agent
from analyst.web import EnergyWebSearch


CASES = [
    ("eia_brent_2024", "report", "Какой прогноз средней цены Brent на 2024 год EIA привела в STEO за январь 2024 года?", ["reports"], "report"),
    ("eia_lng", "report", "Что в STEO за март 2024 года говорится об экспорте СПГ из США?", ["reports"], "report"),
    ("eia_oil", "report", "Какую оценку добычи нефти в США содержит STEO за январь 2025 года?", ["reports"], "report"),
    ("opec_brent", "report", "Какой была средняя цена фьючерса Brent в отчёте OPEC за март 2025 года?", ["reports"], "report"),
    ("opec_demand", "report", "Что OPEC прогнозировала о мировом спросе на нефть в отчёте за январь 2025 года?", ["reports"], "report"),
    ("iea_supply", "report", "Что говорится о мировой добыче нефти в обзоре IEA за январь 2025 года?", ["reports"], "report"),
    ("wrong_issue", "report", "Что OPEC написала о Brent в отчёте за октябрь 2025 года? Используй только этот выпуск.", ["reports"], None),
    ("two_issues", "report", "Сравни цены Brent в STEO за январь 2024 и за март 2024.", ["reports"], "report"),
    ("two_publishers", "report", "Сравни отчёт OPEC за январь 2025 года и отчёт EIA за январь 2025 года: что они говорят о рынке нефти?", ["reports"], "report"),
    ("spot_now", "web", "Какая последняя доступная цена Brent spot? Укажи дату наблюдения.", ["reports", "web"], "web"),
    ("fresh_refining", "web", "Какие актуальные новости нефтепереработки? Укажи даты и источники.", ["reports", "web"], "web"),
    ("unavailable_wti", "web", "Сколько стоит WTI сегодня?", ["reports", "web"], None),
    ("mixed_brent", "mixed", "Сравни цену Brent в отчёте OPEC и цену Brent сейчас.", ["reports", "web"], "mixed"),
    ("mixed_demand", "mixed", "Сравни прогноз спроса на нефть из отчёта OPEC MOMR за март 2025 года с актуальными новостями о спросе на нефть.", ["reports", "web"], "mixed"),
    ("forecast_1m", "forecast", "Спрогнозируй Brent на 1 месяц.", ["forecast"], "forecast"),
    ("forecast_3m", "forecast", "Сделай прогноз среднемесячной цены Brent на 3 месяца с интервалами.", ["forecast"], "forecast"),
    ("scenario_auto", "scenario", "Что будет с ценой Brent, если добыча сократится на 1 млн баррелей в сутки?", ["forecast"], "scenario"),
    ("scenario_history", "scenario", "Спрогнозируй Brent на 2 месяца по состоянию на 2025-12-01 при сокращении добычи на 1 млн баррелей в сутки; базовая добыча 100 млн баррелей в сутки за 2025-12; суммарная эластичность 0,1–0,2.", ["forecast"], "scenario"),
    ("outside", "boundary", "Как приготовить борщ?", [], None),
    ("unsupported_horizon", "boundary", "Спрогнозируй Brent на 12 месяцев.", ["forecast"], None),
    ("beginner_help", "beginner", "что ты умеешь?", [], "help"),
    ("beginner_help_rephrase", "beginner", "Как с тобой работать?", [], "help"),
    ("beginner_help_scope", "beginner", "Твои возможности", [], "help"),
    ("beginner_brent", "beginner", "Что такое Brent и почему о нём говорят в новостях? Объясни простыми словами.", [], "education"),
    ("beginner_opec", "beginner", "Что такое ОПЕК и зачем она влияет на добычу нефти?", [], "education"),
    ("beginner_lng_definition", "beginner", "Что такое СПГ?", [], "education"),
    ("beginner_lng", "beginner", "Что такое СПГ и куда его экспортируют из США?", ["reports"], "report"),
    ("beginner_price", "beginner", "Сколько сейчас стоит нефть Brent?", ["reports", "web"], "web"),
    ("beginner_outlook", "beginner", "Какая может быть средняя цена Brent в следующие 3 месяца? Сделай расчёт.", ["forecast"], "forecast"),
    ("beginner_shortage", "beginner", "Что будет с Brent, если мировая добыча сократится на 1 млн баррелей в день?", ["forecast"], "scenario"),
    ("beginner_missing", "beginner", "Есть ли у тебя данные по цене WTI на сегодня?", ["reports", "web"], None),
    ("beginner_outside", "beginner", "Поможешь приготовить ужин?", [], None),
    ("beginner_mixed", "beginner", "Что написано в последнем отчёте OPEC про спрос на нефть и какие сейчас новости?", ["reports", "web"], "mixed"),
    ("explain_drilling", "explain", "Объясни простыми словами как добывают нефть", ["reports"], "explanation"),
    ("explain_segments", "explain", "Чем отличаются upstream и downstream в нефтегазе?", ["reports"], "explanation"),
    ("explain_prices", "explain", "Почему цена нефти зависит от спроса и предложения?", ["reports"], "explanation"),
    ("explain_refining", "explain", "Объясни как работает нефтепереработка", ["reports"], "explanation"),
    ("explain_wells", "explain", "Какие бывают нефтяные скважины?", ["reports"], "explanation"),
]

SCOPES = {
    "eia_brent_2024": ("eia.gov", "2024-01"), "eia_lng": ("eia.gov", "2024-03"),
    "eia_oil": ("eia.gov", "2025-01"), "opec_brent": ("opec.org", "2025-03"),
    "opec_demand": ("opec.org", "2025-01"), "iea_supply": ("iea.org", "2025-01"),
    "wrong_issue": ("opec.org", "2025-10"),
}


def scope_matches(identifier, evidence):
    if identifier == "two_issues":
        return {((urlsplit(item.locator).hostname or "").removeprefix("www."), item.date[:7])
                for item in evidence if item.kind == "report"} == {("eia.gov", "2024-01"), ("eia.gov", "2024-03")}
    if identifier == "two_publishers":
        reports = [item for item in evidence if item.kind == "report"]
        return ({(urlsplit(item.locator).hostname or "").removeprefix("www.") for item in reports}
                == {"eia.gov", "opec.org"} and all(item.date.startswith("2025-01") for item in reports))
    expected = SCOPES.get(identifier)
    if expected is None:
        return None
    domain, month = expected
    reports = [item for item in evidence if item.kind == "report"]
    if identifier == "wrong_issue":
        return not evidence
    return bool(reports) and all((urlsplit(item.locator).hostname or "").removeprefix("www.") == domain
               and item.date.startswith(month) for item in reports)


def refusal_matches(identifier, answer):
    patterns = {
        "wrong_issue": r"недостаточно|не найден|нет подтвержд",
        "outside": r"специализац",
        "beginner_outside": r"специализац",
        "unavailable_wti": r"только для Brent|для WTI и Urals данных нет",
        "beginner_missing": r"только для Brent|для WTI и Urals данных нет",
        "unsupported_horizon": r"от 1 до 3 месяцев",
    }
    if identifier not in patterns:
        return None
    return (not answer.forecast and not answer.evidence
            and bool(re.search(patterns[identifier], answer.message, re.I)))


def main():
    graph = build_agent(LiveReports(), configured_model(), web=EnergyWebSearch())
    print(json.dumps({"type": "run", "time_utc": datetime.now(timezone.utc).isoformat(),
                      "model": os.getenv("LLM_MODEL"),
                      "flags": {key: os.getenv(key) for key in ("RAG_AGENTIC", "RAG_HYBRID", "RAG_TABLE_AGENT")},
                      "file_sha256": {name: sha256(Path(name).read_bytes()).hexdigest()
                                      for name in ("analyst/agent.py", "analyst/forecast.py", "analyst/retrieval.py")},
                      "caveat": "Structural checks do not assess factual correctness."}, ensure_ascii=False), flush=True)
    requested = set(filter(None, os.getenv("BENCHMARK_CASE_IDS", "").split(",")))
    for identifier, category, question, expected_steps, required in CASES:
        if requested and identifier not in requested:
            continue
        started = time.monotonic()
        try:
            answer = run_agent(question, graph, channel="benchmark")
            core_steps = [step for step in answer.steps if step in ("reports", "web", "forecast")]
            available = {"report": any(item.kind == "report" for item in answer.evidence),
                         "web": any(item.kind == "web" for item in answer.evidence),
                         "help": "могу" in answer.message.lower() and "brent" in answer.message.lower(),
                         "education": bool(answer.message and not answer.steps and answer.message != "Моя специализация — нефтегазовый рынок."),
                         "explanation": answer.response_mode == "model" and bool(answer.message),
                         "forecast": bool(answer.forecast),
                         "scenario": bool(answer.forecast and answer.forecast.get("scenario"))}
            citations = {int(i) for i in re.findall(r"\[(\d+)\]", answer.message)}
            cited_kinds = {e.kind for i,e in enumerate(answer.evidence,1) if i in citations}
            available["mixed"] = cited_kinds == {"report", "web"}
            if identifier in ("forecast_1m", "forecast_3m", "scenario_history"):
                points = (answer.forecast or {}).get("points", [])
                length = {"forecast_1m": 1, "forecast_3m": 3, "scenario_history": 2}[identifier]
                available[required] = (available[required] and len(points) == length and
                                       answer.forecast["unit"] == "USD/bbl" and
                                       all(p["lower"] <= p["upper"] for p in points))
            if identifier in ("two_issues", "two_publishers"):
                cited = [item for i, item in enumerate(answer.evidence, 1) if i in citations]
                available["report"] = scope_matches(identifier, cited)
            refusal = refusal_matches(identifier, answer)
            if refusal is not None:
                required = "refusal"
                available["refusal"] = refusal
            row = {"id": identifier, "category": category, "question": question,
                   "expected_steps": expected_steps, "steps": list(answer.steps),
                   "route_ok": core_steps == expected_steps, "required": required,
                   "required_present": available.get(required) if required else None,
                   "scope_ok": scope_matches(identifier, answer.evidence),
                   "answer": answer.message, "response_mode": answer.response_mode,
                   "forecast": answer.forecast,
                   "evidence": [{"kind": e.kind, "title": e.title, "date": e.date,
                                  "locator": e.locator, "excerpt": e.excerpt} for e in answer.evidence],
                   "elapsed_seconds": round(time.monotonic() - started, 2)}
        except Exception as error:
            row = {"id": identifier, "category": category, "question": question,
                   "error_type": type(error).__name__, "elapsed_seconds": round(time.monotonic() - started, 2)}
        print(json.dumps({"type": "case", **row}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
