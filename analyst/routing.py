"""Разбор периода, сценария и частей вопроса до обращения к модели."""

from datetime import date
import re
from typing import Literal

from pydantic import BaseModel, Field

from .retrieval import issue_date_range
from .workflow import classify


SHOCK_PATTERN = (
    r"(?:сокращени\w*\s+(?:миров\w*\s+)?добыч\w*|снижени\w*\s+(?:миров\w*\s+)?добыч\w*|"
    r"добыч\w*\s+(?:сократ\w*|сниз\w*))\s+на\s+"
    r"(\d+(?:[.,]\d+)?)\s*млн\s*(?:барр\w*|б)(?:\s*/\s*с|\s+в\s+сутки|\s+в\s+день)"
)


REPORT = re.compile(r"отч[её]т|обзор|выпуск|\b(?:steo|momr|omr)\b", re.I)
NEWS = re.compile(
    r"(?:\s+(?:с|со|и|а также|а)\s+|[.!?;]\s+)(?:отдельно\s+)?"
    r"(?:(?:найди|покажи|укажи|приведи|проверь|узнай)\s+)?((?:(?:каки\w*|что|есть|сейчас|сегодня|из|по|в)\s+)*"
    r"(?:(?:(?:актуальн\w*|последн\w*|свеж\w*)\s+)?новост\w*|"
    r"(?:последн\w*|свеж\w*|актуальн\w*|текущ\w*)\s+(?:доступн\w*\s+)?"
    r"(?:цен\w*|котиров\w*)\s+(?:на\s+)?(?:brent|брент|wti|urals)\b|"
    r"(?:цен\w*|котиров\w*)\s+(?:на\s+)?(?:brent|брент|wti|urals)\s+(?:сейчас|сегодня)|"
    r"(?:данн\w*|информаци\w*)\s+(?:из\s+)?(?:интернет\w*|веб\w*)).*)",
    re.I,
)


def report_request(question):
    if not REPORT.search(question):
        return bool(issue_date_range(question))
    return bool(
        re.search(r"\b(?:steo|momr|omr|eia|iea|opec|мэа|опек|lng|спг|брент)\b", question, re.I)
        or classify(question) != "outside" or issue_date_range(question)
        or re.search(r"добыч|баррел|бензин|топлив|сланц|энерги|спрос", question, re.I)
    )


def split_mixed_question(question):
    if not report_request(question):
        return question, None
    match = NEWS.search(question)
    if not match:
        return question, None
    report, news = question[: match.start()].strip(" ,"), match[1].strip()
    if not REPORT.search(report):
        return question, None
    if "новост" in news.lower() and not re.search(r"спрос|нефт|газ|спг|brent|wti|urals", news, re.I):
        topic = re.search(
            r"спрос\w*(?:\s+на\s+(?:нефть|газ|спг))?|нефт\w*|газ\w*|спг|brent|wti|urals", report, re.I
        )
        if topic:
            if re.fullmatch(r"спрос\w*(?: на нефть)?", topic[0], re.I):
                news = "global oil demand news"
            else:
                news = news.rstrip("?") + " " + topic[0]
    return report, news


MONTHS = {
    "один": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
}
HORIZON = re.compile(r"\b(\d+|" + "|".join(MONTHS) + r")\s*(?:месяц\w*|мес)\b", re.I)
OTHER = re.compile(
    r"\b(?:на|через|за)\s+(?:\w+\s+)?(?:год\w*|лет|полгода|недел\w*|дней|день|дня)\b", re.I
)


def requested_horizon(question):
    values = [int(x) if x.isdecimal() else MONTHS[x] for x in HORIZON.findall(question.lower())]
    if (
        OTHER.search(question)
        or len(set(values)) > 1
        or re.search(r"\d+\s*(?:[.,–—-]|или|и)\s*\d+\s*мес", question, re.I)
    ):
        return 0
    if re.search(r"\b(?:полтора|полторы|несколько|пару|\w+\s+или\s+\w+)\s+месяц"
                 r"|\b(?:на|через)\s+(?:\d+|два|три|четыре)\s+квартал"
                 r"|\b(?:на|через)\s+-\d+\s*мес", question, re.I):
        return 0
    if values:
        return values[0]
    if re.search(r"\b(?:на|через)\s+(?:один\s+)?квартал\b", question, re.I):
        return 3
    if re.search(r"\b(?:на|через)\s+(?:следующий\s+)?месяц\b", question, re.I):
        return 1
    return None


def time_error(question):
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", question)
    if len(set(dates)) > 1:
        return "Укажите одну дату среза в формате ГГГГ-ММ-01."
    if re.search(r"\b\d{4}-\d{1,2}-\d{1,2}\b", re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", question)):
        return "Проверьте дату среза. Нужна дата вида ГГГГ-ММ-01."
    if dates:
        try:
            if date.fromisoformat(dates[0]).day != 1:
                return "Для месячного ряда укажите дату среза в формате ГГГГ-ММ-01."
        except ValueError:
            return "Проверьте дату среза. Нужна существующая дата вида ГГГГ-ММ-01."
    return None


def scenario_inputs(question):
    """Parse explicitly labelled assumptions; never infer a causal coefficient."""
    number = r"(\d+(?:[.,]\d+)?)"
    patterns = (
        SHOCK_PATTERN,
        r"базовая\s+добыча\s*[:=]?\s*"
        + number
        + r"\s*млн\s*(?:барр\w*|б)(?:\s*/\s*с|\s+в\s+сутки)\s+за\s+(\d{4}-\d{2})",
        r"суммарная\s+эластичность\s*[:=]?\s*" + number + r"\s*[-–—]\s*" + number,
    )
    matches = [list(re.finditer(pattern, question, re.I)) for pattern in patterns]
    if any(len(group) != 1 for group in matches):
        return None
    shock, baseline, elasticity = (group[0] for group in matches)
    if re.search(r"\s+(?:и|или)\s+на\s+\d+(?:[.,]\d+)?\s*млн", question[shock.end() :], re.I):
        return None

    def number_value(value):
        return float(value.replace(",", "."))

    return (
        number_value(shock[1]),
        number_value(baseline[1]),
        baseline[2],
        number_value(elasticity[1]),
        number_value(elasticity[2]),
    )


def automatic_scenario_shock(question):
    if re.search(r"базов\w*\s+добыч|эластичност|\b(?:и|или)\s+на\s+\d", question, re.I):
        return None
    found = re.findall(SHOCK_PATTERN, question, re.I)
    return float(found[0].replace(",", ".")) if len(found) == 1 else None


class Route(BaseModel):
    intent: Literal["outside", "help", "clarify_price", "education", "explain", "research", "fresh", "forecast"]
    benchmark: Literal["Brent", "WTI", "Urals"] | None = None
    horizon_months: int = Field(default=3, ge=1, le=3)
    as_of: date | None = None
    scenario: bool = False


def offline_route(question):
    normalized = question.casefold()
    intent = classify(question)
    if "брент" in normalized:
        intent = classify(normalized.replace("брент", "brent"))
    if re.search(r"\b(?:спг|lng)\b", normalized) and intent == "outside":
        intent = "research"
    future_horizon = bool(
        re.search(r"\bчерез\b", normalized) and requested_horizon(normalized) is not None
    )
    if re.search(r"\bbrent\b|брент", normalized) and (
        re.search(r"прогноз|спрогноз|рассчита|расч[её]т", normalized)
        and re.search(r"месяц|\bмес\b", normalized)
        or future_horizon
    ):
        intent = "forecast"
    if re.search(SHOCK_PATTERN, normalized, re.I):
        intent = "forecast"
    if report_request(question) or (
        intent == "forecast" and re.search(r"отч[её]т|выпуск|\beia\b|\bsteo\b", normalized)
    ):
        intent = "research"
    elif intent == "forecast" and re.search(r"сегодня|сейчас|новост", normalized):
        intent = "fresh"
    benchmark = next((name for name in ("Brent", "WTI", "Urals") if name.lower() in normalized), None)
    if benchmark is None and "брент" in normalized:
        benchmark = "Brent"
    horizon = requested_horizon(normalized)
    months = horizon if horizon is not None else 3
    as_of = re.search(r"\b\d{4}-\d{2}-\d{2}\b", normalized)
    return Route(
        intent=intent,
        benchmark=benchmark,
        horizon_months=months if 1 <= months <= 3 else 3,
        as_of=date.fromisoformat(as_of[0]) if as_of and not time_error(question) else None,
        scenario=bool(
            re.search(
                r"если|при условии|сценари|\d+\s*%|сокращени\w*\s+добыч|снижени\w*\s+добыч", normalized
            )
            or re.search(SHOCK_PATTERN, normalized)
            or horizon
            and not 1 <= months <= 3
        ),
    )
