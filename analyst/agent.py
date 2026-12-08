"""LangGraph agent over the report index and historical Brent model."""
from dataclasses import asdict, dataclass
from datetime import date
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
from time import monotonic
from typing import Literal, TypedDict
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .contracts import Evidence, Retrieval, Search
from .forecast import DATASET as PRICE_DATASET, SOURCE, METHODS, backtest, load_series, shift_month
from .retrieval import issue_date_range
from .telemetry import graph_step, invoke_model, observation, update
from .web import BRENT_TITLE, oil_price_question
from .workflow import classify


logger = logging.getLogger(__name__)
PROMPT = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8")
PROMPT_VERSION = sha256(PROMPT.encode()).hexdigest()[:12]
MAX_MODEL_OUTPUT_TOKENS = 1200
MAX_SOURCE_CHARS = 2400
RUSSIAN_WORD = re.compile(r"[А-Яа-яЁё]{2,}")


class Route(BaseModel):
    intent: Literal["outside", "research", "fresh", "forecast"]
    benchmark: Literal["Brent", "WTI", "Urals"] | None = None
    horizon_months: int = Field(default=3, ge=1, le=3)
    as_of: date | None = None
    scenario: bool = False


class Finding(BaseModel):
    text: str
    sources: list[int] = Field(min_length=1)


class Synthesis(BaseModel):
    findings: list[Finding] = Field(min_length=1, max_length=5)


@dataclass(frozen=True)
class AgentAnswer:
    message: str
    steps: tuple[str, ...]
    evidence: tuple[Evidence, ...] = ()
    forecast: dict | None = None
    response_mode: Literal["local", "model"] = "local"


class RequestUsage(BaseCallbackHandler):
    """Collect per-request usage without logging prompts, responses or credentials."""

    def __init__(self):
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def on_llm_end(self, response, **kwargs):
        self.llm_calls += 1
        message = getattr(response.generations[0][0], "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)


class State(TypedDict, total=False):
    question: str
    route: Route
    steps: tuple[str, ...]
    retrieval: Retrieval
    forecast: dict
    status: str
    web_status: str
    error_type: str
    answer: AgentAnswer


def offline_route(question):
    normalized = question.casefold()
    intent = classify(question)
    if issue_date_range(question) or (
        intent == "forecast" and re.search(r"отч[её]т|выпуск|\beia\b|\bsteo\b", normalized)
    ):
        intent = "research"
    elif intent == "forecast" and re.search(r"сегодня|сейчас|новост", normalized):
        intent = "fresh"
    benchmark = next((name for name in ("Brent", "WTI", "Urals") if name.lower() in normalized), None)
    if benchmark is None and "брент" in normalized:
        benchmark = "Brent"
    horizon = re.search(r"\b(\d+)\s*(?:месяц|мес\b)", normalized)
    months = int(horizon[1]) if horizon else 3
    as_of = re.search(r"\b\d{4}-\d{2}-\d{2}\b", normalized)
    return Route(intent=intent, benchmark=benchmark, horizon_months=months if 1 <= months <= 3 else 3,
                 as_of=date.fromisoformat(as_of[0]) if as_of else None,
                 scenario=bool(re.search(r"если|при условии|сценари|\d+\s*%", normalized) or
                               horizon and not 1 <= months <= 3))


class StaleForecastData(ValueError):
    """The latest complete monthly observation is missing."""


def calculate_brent(route, dataset=PRICE_DATASET, *, today=None):
    months, prices = load_series(dataset)
    if route.as_of:
        if route.as_of not in months:
            raise ValueError(f"Месяц среза отсутствует. Последний месяц ряда: {months[-1]}.")
        count = months.index(route.as_of) + 1
        months, prices = months[:count], prices[:count]
    else:
        current_month = (today or date.today()).replace(day=1)
        if shift_month(months[-1], 1) != current_month:
            raise StaleForecastData(
                f"Для актуального прогноза Brent нужен полный ряд по предыдущий месяц. "
                f"Последний месяц данных: {months[-1]:%Y-%m}. "
                f"Для исторического расчёта укажите дату среза, например {months[-1].isoformat()}."
            )
    method, bounds, _ = backtest(prices)
    points = []
    for horizon, (value, (low, high)) in enumerate(zip(METHODS[method](prices), bounds), 1):
        if horizon > route.horizon_months:
            break
        points.append({"month": shift_month(months[-1], horizon).isoformat(),
                       "value": round(value, 2), "lower": round(value + low, 2),
                       "upper": round(value + high, 2)})
    return {"benchmark": "Brent", "method": method, "as_of": months[-1].isoformat(),
            "unit": "USD/bbl", "coverage": 0.9, "source": SOURCE, "points": points}


def configured_model():
    from dotenv import load_dotenv

    load_dotenv(override=False)
    key, name = os.getenv("LLM_API_KEY"), os.getenv("LLM_MODEL")
    if not key and not name:
        return None
    if not key or not name:
        raise ValueError("Для LLM заполните одновременно LLM_MODEL и LLM_API_KEY.")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=name, api_key=key, base_url=os.getenv("LLM_BASE_URL") or None,
                      max_tokens=MAX_MODEL_OUTPUT_TOKENS, timeout=30, max_retries=0)


class LiveReports:
    def __init__(self, url=None):
        from .retrieval import QDRANT_URL, Qdrant

        self.client = Qdrant(url or os.getenv("QDRANT_URL") or QDRANT_URL)
        self.searcher = None

    def search(self, question):
        from .retrieval import DATASET, E5, ReportSearch, load_records

        if self.client.request("GET", "/collections/steo", missing_ok=True) is None:
            raise RuntimeError("Индекс STEO отсутствует.")
        if self.searcher is None:
            records = load_records(DATASET) if DATASET.exists() else ()
            self.searcher = ReportSearch(self.client, E5(), records=records)
        return self.searcher.search(question)


def build_agent(reports: Search, model=None, web: Search | None = None):
    planner = model.with_structured_output(Route, method="function_calling", include_raw=True) if model else None
    writer = model.with_structured_output(Synthesis, method="function_calling", include_raw=True) if model else None

    model_name = getattr(model, "model_name", None)

    @graph_step("route")
    def route(state):
        question = state["question"]
        fallback = offline_route(question)
        if web is not None and oil_price_question(question) and (
            re.search(r"сегодня|сейчас|текущ|последн|актуальн|\btoday\b|\blatest\b", question, re.I)
            or not re.search(r"[12]\d{3}|отч[её]т|выпуск|вчера|в прошлом", question, re.I)
        ) and not issue_date_range(question):
            return {"route": Route(intent="fresh")}
        if planner is None:
            return {"route": fallback}
        try:
            plan = invoke_model(planner, [
                ("system", "Маршрутизируй запрос нефтегазовому аналитику. research — сведения из "
                 "отчётов, включая чужие опубликованные прогнозы. fresh — актуальные события или "
                 "текущая цена. forecast — собственный расчёт Brent на 1–3 месяца. outside — другое. "
                 "Укажи as_of только для явно запрошенной даты среза. Пометь условный сценарий "
                 "или горизонт свыше трёх месяцев как scenario."),
                ("human", question),
            ], name="choose-tool", model_name=model_name)
            if plan is not None:
                if plan.intent == "forecast" and fallback.scenario:
                    plan.scenario = True
                return {"route": plan}
        except Exception as error:
            logger.warning("Model routing unavailable (%s)", type(error).__name__)
        return {"route": fallback, "status": "Маршрутизация выполнена локально."}

    @graph_step("qdrant-retrieval")
    def report(state):
        steps = (*state.get("steps", ()), "reports")
        try:
            result = reports.search(state["question"])
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("STEO unavailable (%s)", type(error).__name__)
            return {"steps": steps, "status": "Поиск по индексу STEO недоступен.",
                    "error_type": type(error).__name__}
        return {"steps": steps, "retrieval": result}

    @graph_step("brent-forecast")
    def forecast(state):
        plan = state["route"]
        if plan.benchmark != "Brent" or plan.scenario:
            return {"steps": ("forecast",), "status":
                    "Доступен исторический расчёт Brent на 1–3 месяца без условных сценариев."}
        try:
            result = calculate_brent(plan)
        except StaleForecastData as error:
            return {"steps": ("forecast",), "status": str(error), "error_type": type(error).__name__}
        except (OSError, ValueError, KeyError) as error:
            logger.warning("Brent forecast unavailable (%s)", type(error).__name__)
            return {"steps": ("forecast",), "status": "Расчёт недоступен для этого среза ряда Brent.",
                    "error_type": type(error).__name__}
        return {"steps": ("forecast",), "forecast": result}

    @graph_step("web-search")
    def search_web(state):
        steps = (*state.get("steps", ()), "web")
        current = state.get("retrieval", Retrieval((), False))
        try:
            result = web.search(state["question"])
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Web search unavailable (%s)", type(error).__name__)
            return {"steps": steps, "web_status": "Веб-поиск недоступен.",
                    "error_type": type(error).__name__}
        return {"steps": steps, "retrieval":
                Retrieval(current.items + result.items, result.sufficient or current.sufficient),
                "web_status": "" if result.sufficient else "Веб-поиск не подтвердил актуальные сведения."}

    @graph_step("respond")
    def respond(state):
        intent = state["route"].intent
        steps = state.get("steps", ())
        result = state.get("retrieval", Retrieval((), False))
        prediction = state.get("forecast")
        response_mode = "local"
        if intent == "outside":
            message = "Моя специализация — нефтегазовый рынок."
        elif intent == "fresh" and result.items and result.items[0].title == BRENT_TITLE:
            message = result.items[0].excerpt + " [1]"
            if not result.sufficient:
                message = "Свежая цена Brent не подтверждена. " + message
        elif intent == "fresh" and (web is None or state.get("web_status")):
            message = ("Актуальный веб-источник ещё не подключён." if web is None else state["web_status"])
            if any(item.kind == "report" for item in result.items):
                message += " Ниже доступны архивные выдержки STEO."
            elif state.get("status"):
                message += " " + state["status"]
        elif prediction:
            if state["route"].as_of is not None:
                message = f"Исторический расчёт Brent по данным ряда до {prediction['as_of']}."
            else:
                message = f"Расчёт среднемесячной цены Brent по данным ряда до {prediction['as_of'][:7]}."
        elif result.sufficient and result.items:
            message = "Найдены материалы по запросу."
            if writer:
                indexed = [
                    {"id": i, **asdict(item), "excerpt": item.excerpt[:MAX_SOURCE_CHARS]}
                    for i, item in enumerate(result.items, 1)
                ]
                try:
                    russian_question = bool(RUSSIAN_WORD.search(state["question"]))
                    instructions = (
                        PROMPT + "\nСсылайся на материалы через целые идентификаторы "
                        "в поле sources. В тексте каждого вывода не вставляй URL."
                    )
                    if russian_question:
                        instructions += (
                            "\nВсе поля findings.text напиши по-русски. Названия отчётов, "
                            "организаций и марки нефти можно сохранить в оригинале."
                        )
                    payload = json.dumps({"question": state["question"], "evidence": indexed},
                                         ensure_ascii=False)
                    synthesis = invoke_model(writer, [("system", instructions), ("human", payload)],
                                             name="synthesize", model_name=model_name)
                    if (russian_question and synthesis and
                            any(not RUSSIAN_WORD.search(finding.text) for finding in synthesis.findings)):
                        logger.info("Retrying synthesis after answer language mismatch")
                        synthesis = invoke_model(writer, [
                            ("system", instructions + "\nПредыдущий ответ был на английском. "
                             "Повтори выводы строго на русском, сохрани цифры и номера источников."),
                            ("human", payload),
                        ], name="retry-answer-language", model_name=model_name)
                    if synthesis and all(1 <= i <= len(indexed) for finding in synthesis.findings
                                         for i in finding.sources) and (
                        not russian_question or
                        all(RUSSIAN_WORD.search(finding.text) for finding in synthesis.findings)
                    ):
                        message = "\n\n".join(f"{finding.text} " +
                                              " ".join(f"[{i}]" for i in finding.sources)
                                              for finding in synthesis.findings)
                        response_mode = "model"
                except Exception as error:
                    logger.warning("Model synthesis unavailable (%s)", type(error).__name__)
        else:
            message = state.get("status", "Подтверждённых данных недостаточно.")
        return {"answer": AgentAnswer(message, steps, result.items, prediction, response_mode)}

    graph = StateGraph(State)
    graph.add_node("route", route)
    graph.add_node("reports", report)
    graph.add_node("forecast", forecast)
    graph.add_node("respond", respond)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", lambda state: state["route"].intent,
                                {"outside": "respond", "research": "reports",
                                 "fresh": "web" if web is not None else "reports", "forecast": "forecast"})
    if web is None:
        graph.add_edge("reports", "respond")
    else:
        graph.add_node("web", search_web)
        graph.add_conditional_edges(
            "reports",
            lambda state: "web" if state["route"].intent == "research" and
            not state.get("retrieval", Retrieval((), False)).sufficient else "respond",
            {"web": "web", "respond": "respond"},
        )
        graph.add_conditional_edges(
            "web",
            lambda state: "reports" if state["route"].intent == "fresh" and
            state.get("web_status") and not oil_price_question(state["question"]) else "respond",
            {"reports": "reports", "respond": "respond"},
        )
    graph.add_edge("forecast", "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def run_agent(question, graph, *, channel="cli"):
    question = question.strip()
    if not 1 <= len(question) <= 2000:
        raise ValueError("Введите вопрос длиной от 1 до 2000 символов.")
    request_id = uuid4().hex
    started = monotonic()
    usage = RequestUsage()
    with observation("oil-gas-analyst", as_type="agent",
                     metadata={"channel": channel, "prompt_version": PROMPT_VERSION}) as span:
        if span is not None:
            request_id = span.trace_id
        result = graph.invoke({"question": question}, config={"callbacks": [usage]})["answer"]
        update(span, metadata={"request_id": request_id},
               output={"steps": list(result.steps), "response_mode": result.response_mode,
                             "llm_calls": usage.llm_calls, "input_tokens": usage.input_tokens,
                             "output_tokens": usage.output_tokens})
    logger.info(
        "request_id=%s elapsed_ms=%d steps=%s response_mode=%s llm_calls=%d "
        "input_tokens=%d output_tokens=%d",
        request_id, (monotonic() - started) * 1000, ",".join(result.steps),
        result.response_mode, usage.llm_calls, usage.input_tokens, usage.output_tokens,
    )
    return result
