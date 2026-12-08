"""Synthetic scenario fixtures. No market data or external requests."""
from .contracts import Evidence, Forecast, Retrieval
from .workflow import answer

QUESTIONS = (
    "Что в учебном отчёте сказано о спросе на нефть?",
    "Какова цена Brent сегодня?",
    "Сопоставь учебный отчёт о спросе на нефть и свежие новости.",
    "Спрогнозируй Brent на 3 месяца.",
    "Как испечь хлеб?",
)


class DemoReports:
    def search(self, question: str) -> Retrieval:
        if question not in (QUESTIONS[0], QUESTIONS[2]):
            return Retrieval((), False)
        item = Evidence("report", "Учебный отчёт", "2025-01-01", "стр. 1",
                        "В учебном сценарии спрос остаётся стабильным.")
        return Retrieval((item,), True)


class DemoWeb:
    def search(self, question: str) -> Retrieval:
        if question not in (QUESTIONS[1], QUESTIONS[2]):
            return Retrieval((), False)
        item = Evidence("web", "Учебная лента", "2025-02-01", "https://example.org/demo",
                        "Синтетическая котировка для проверки интерфейса — 70 USD/bbl.")
        return Retrieval((item,), True)


class DemoPrices:
    def predict(self, question: str) -> Forecast | None:
        if question != QUESTIONS[3]:
            return None
        return Forecast("Brent", "2025-01-01", 3, "synthetic fixture", 70, 60, 80, 0.9, "USD/bbl")


def run_demo(question: str):
    return answer(question, DemoReports(), DemoWeb(), DemoPrices())
