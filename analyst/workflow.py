from typing import Literal

from .contracts import Answer, PriceModel, Search

Intent = Literal["outside", "research", "fresh", "forecast"]


def classify(question: str) -> Intent:
    """Small Russian-language baseline for offline routing tests."""
    q = question.casefold()
    if not any(term in q for term in ("нефт", "газ", "brent", "urals", "wti", "опек", "opec")):
        return "outside"
    if any(term in q for term in ("прогноз", "спрогноз", "диапазон")):
        return "forecast"
    if any(term in q for term in ("сегодня", "сейчас", "свеж", "последн", "новост")):
        return "fresh"
    return "research"


def answer(question: str, reports: Search, web: Search, prices: PriceModel) -> Answer:
    question = question.strip()
    if not 1 <= len(question) <= 2000:
        raise ValueError("Введите вопрос длиной от 1 до 2000 символов.")
    intent = classify(question)
    if intent == "outside":
        return Answer("Моя специализация — нефтегазовый рынок. Уточните отраслевой вопрос.", ())
    if intent == "forecast":
        prediction = prices.predict(question)
        message = "Расчёт выполнен." if prediction else "Для этого запроса расчёт недоступен."
        return Answer(message, ("forecast",), forecast=prediction)
    result = reports.search(question)
    evidence = result.items
    steps = ["reports"]
    sufficient = result.sufficient and bool(evidence)
    if intent == "fresh" or not sufficient:
        extra = web.search(question)
        evidence += extra.items
        steps.append("web")
        sufficient = (extra.sufficient and bool(extra.items)) or (intent != "fresh" and sufficient)
    message = "Найдены материалы по запросу." if sufficient else "Подтверждённых данных недостаточно."
    return Answer(message, tuple(steps), evidence)
