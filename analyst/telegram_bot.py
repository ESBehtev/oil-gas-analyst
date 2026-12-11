"""Private Telegram interface for the analyst graph."""
import asyncio
import logging
import os
import re
from time import monotonic

from dotenv import load_dotenv
from telegram import LinkPreviewOptions, Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from .agent import AgentAnswer, HELP_MESSAGE, LiveReports, build_agent, configured_model, run_agent
from .web import EnergyWebSearch


logger = logging.getLogger(__name__)
# Allow for characters represented by two UTF-16 code units in Telegram.
MESSAGE_CHARS = 1900


def format_answer(answer: AgentAnswer) -> list[str]:
    parts = [answer.message]
    if answer.forecast:
        forecast = answer.forecast
        rows = [f"Brent · {forecast['method']} · USD/барр.",
                f"Последний месяц данных: {forecast['as_of']}"]
        rows.extend(
            f"{point['month'][:7]}: {point['value']:.2f} "
            f"(90%: {point['lower']:.2f}–{point['upper']:.2f})"
            for point in forecast["points"]
        )
        rows.append(forecast["source"])
        parts.append("\n".join(rows))
    if answer.evidence:
        sources = []
        for index, evidence in enumerate(answer.evidence, 1):
            sources.append(f"[{index}] {evidence.title} · {evidence.date}\n{evidence.locator}")
            if answer.response_mode == "local" and evidence.excerpt not in answer.message:
                sources.append(evidence.excerpt[:750])
        parts.append("\n".join(sources))
    body = "\n\n".join(parts)
    messages = []
    while len(body) > MESSAGE_CHARS:
        end = body.rfind("\n", 0, MESSAGE_CHARS)
        if end < MESSAGE_CHARS // 2:
            end = MESSAGE_CHARS
        messages.append(body[:end])
        body = body[end:].lstrip("\n")
    if body:
        messages.append(body)
    return messages



BENCHMARK = re.compile(r"\b(?:Brent|WTI|Urals)\b|брент\w*|юралс\w*", re.I)
PRICE_FOLLOWUP = re.compile(r"цен|котиров|сколько\s+стоит|price|quote", re.I)
FORECAST_EXPLANATION = re.compile(
    r"(?:как|чем|каким|какие|почему|с помощью чего|объясни).{0,50}"
    r"(?:прогноз|рассчит|модел|метод)|(?:метод|модел).{0,50}(?:прогноз|расч[её]т)", re.I
)
CONTEXT_TTL_SECONDS = 1800


def resolve_followup(question, context):
    """Resolve short follow-ups using only the preceding successful turn."""
    if not context or monotonic() - context["time"] > CONTEXT_TTL_SECONDS:
        return question, None
    forecast = context.get("forecast")
    if forecast and FORECAST_EXPLANATION.search(question) and not BENCHMARK.search(question):
        names = {"naive": "последняя известная цена", "holt": "экспоненциальное сглаживание Holt",
                 "arima_110": "ARIMA(1,1,0)"}
        points = forecast.get("points", [])
        methods = [f"{point['month'][:7]} — {names.get(point.get('method'), point.get('method', 'не указан'))}"
                   for point in points]
        if methods:
            explanation = ("Для последнего прогноза Brent методы выбраны по горизонтам на исторической "
                           "проверке: " + "; ".join(methods) +
                           ". Интервал построен по ошибкам исторических прогнозов. "
                           "Источник ряда: " + forecast["source"])
            return question, AgentAnswer(explanation, ())
    if (context.get("benchmark") and PRICE_FOLLOWUP.search(question) and
            not BENCHMARK.search(question) and len(question) <= 200 and
            not re.search(r"газ|бензин|дизел|угл|электро|lng|gas|diesel", question, re.I)):
        return question + " " + context["benchmark"], None
    return question, None


def next_context(question, result):
    match = BENCHMARK.search(question)
    benchmark = None
    if match:
        value = match.group().casefold()
        benchmark = "Brent" if value.startswith(("brent", "брент")) else (
            "Urals" if value.startswith(("urals", "юралс")) else "WTI")
    if result.forecast:
        benchmark = result.forecast.get("benchmark", benchmark)
    return {"time": monotonic(), "benchmark": benchmark, "forecast": result.forecast}

def build_application(token, owner_id, graph):
    application = Application.builder().token(token).build()
    owner_chat = filters.ChatType.PRIVATE & filters.User(user_id=owner_id)

    async def start(update, context):
        context.chat_data.clear()
        await update.effective_message.reply_text(HELP_MESSAGE)

    async def help_command(update, context):
        await update.effective_message.reply_text(HELP_MESSAGE)

    async def answer(update, context):
        message = update.effective_message
        question = message.text.strip()
        if not 1 <= len(question) <= 2000:
            await message.reply_text("Введите вопрос длиной от 1 до 2000 символов.")
            return
        resolved, immediate = resolve_followup(question, context.chat_data.get("last_turn"))
        try:
            result = immediate or await asyncio.to_thread(run_agent, resolved, graph, channel="telegram")
        except Exception as error:
            logger.warning("Agent request failed (%s)", type(error).__name__)
            await message.reply_text("Аналитик временно недоступен. Попробуйте позже.")
            return
        if immediate is None:
            context.chat_data["last_turn"] = next_context(resolved, result)
        if os.getenv("OUROBOROS_REVIEW_QUEUE"):
            try:
                from .review_queue import enqueue_review

                await asyncio.to_thread(enqueue_review, question, result)
            except OSError as error:
                logger.warning("Cannot enqueue Ouroboros review (%s)", type(error).__name__)
        for part in format_answer(result):
            await message.reply_text(part, link_preview_options=LinkPreviewOptions(is_disabled=True))

    async def report_error(update, context):
        logger.warning("Telegram handler error (%s)", type(context.error).__name__)

    application.add_handler(CommandHandler("start", start, filters=owner_chat))
    application.add_handler(MessageHandler(owner_chat & filters.TEXT & ~filters.COMMAND, answer))
    application.add_handler(CommandHandler("help", help_command, filters=owner_chat))
    application.add_error_handler(report_error)
    return application


def main():
    load_dotenv(override=False)
    logging.basicConfig(format="%(levelname)s %(name)s %(message)s")
    # HTTP client request URLs may contain the Telegram token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("analyst.agent").setLevel(logging.INFO)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    owner = os.getenv("TELEGRAM_OWNER_ID", "").strip()
    if not token or not owner.isdecimal() or int(owner) <= 0:
        raise SystemExit("Задайте TELEGRAM_BOT_TOKEN и положительный TELEGRAM_OWNER_ID.")
    try:
        model = configured_model()
        application = build_application(token, int(owner), build_agent(LiveReports(), model, web=EnergyWebSearch()))
        application.run_polling(allowed_updates=[Update.MESSAGE], bootstrap_retries=0)
    except Exception as error:
        raise SystemExit(f"Остановка Telegram-бота ({type(error).__name__}).") from None


if __name__ == "__main__":
    main()
