"""Private Telegram interface for the analyst graph."""
import asyncio
import logging
import os

from dotenv import load_dotenv
from telegram import LinkPreviewOptions, Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from .agent import AgentAnswer, LiveReports, build_agent, configured_model, run_agent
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


def build_application(token, owner_id, graph):
    application = Application.builder().token(token).build()
    owner_chat = filters.ChatType.PRIVATE & filters.User(user_id=owner_id)

    async def start(update, context):
        await update.effective_message.reply_text(
            "Нефтегазовый аналитик. Спроси об отчётах EIA или попроси прогноз Brent на 1–3 месяца."
        )

    async def answer(update, context):
        message = update.effective_message
        question = message.text.strip()
        if not 1 <= len(question) <= 2000:
            await message.reply_text("Введите вопрос длиной от 1 до 2000 символов.")
            return
        try:
            result = await asyncio.to_thread(run_agent, question, graph, channel="telegram")
        except Exception as error:
            logger.warning("Agent request failed (%s)", type(error).__name__)
            await message.reply_text("Аналитик временно недоступен. Попробуйте позже.")
            return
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
