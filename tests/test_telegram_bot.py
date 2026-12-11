import unittest
from unittest.mock import Mock, PropertyMock, patch

from telegram import Update

from analyst.agent import AgentAnswer
from analyst.contracts import Evidence
from analyst.telegram_bot import build_application, format_answer, next_context, resolve_followup


class TelegramBotTests(unittest.TestCase):
    def test_only_owner_in_private_chat_can_reach_agent(self):
        app = build_application("123:dummy", 42, Mock())
        handler = app.handlers[0][1]

        def message(user, chat_type):
            return Update.de_json({
                "update_id": 1,
                "message": {"message_id": 1, "date": 0, "text": "Brent?",
                            "chat": {"id": 42 if chat_type == "private" else -100, "type": chat_type},
                            "from": {"id": user, "is_bot": False, "first_name": "Test"}},
            }, app.bot)

        self.assertTrue(handler.check_update(message(42, "private")))
        self.assertFalse(handler.check_update(message(43, "private")))
        self.assertFalse(handler.check_update(message(42, "group")))

    def test_help_command_is_restricted_to_private_owner(self):
        app = build_application("123:dummy", 42, Mock())
        handler = app.handlers[0][2]
        def update(user, chat_type):
            return Update.de_json({"update_id": 1, "message": {
                "message_id": 1, "date": 0, "text": "/help",
                "entities": [{"type": "bot_command", "offset": 0, "length": 5}],
                "chat": {"id": user, "type": chat_type},
                "from": {"id": user, "is_bot": False, "first_name": "Test"}}}, app.bot)
        with patch.object(type(app.bot), "username", new_callable=PropertyMock, return_value="test_bot"):
            self.assertTrue(handler.check_update(update(42, "private")))
            self.assertFalse(handler.check_update(update(43, "private")))
            self.assertFalse(handler.check_update(update(42, "group")))

    def test_followups_use_actual_forecast_and_explicit_new_subject(self):
        forecast = {"benchmark": "Brent", "source": "https://example.com/series", "points": [
            {"month": "2026-12-01", "method": "holt"},
            {"month": "2027-01-01", "method": "arima_110"}]}
        context = next_context("Спрогнозируй Brent", AgentAnswer("", (), forecast=forecast))
        question, answer = resolve_followup("С помощью чего прогноз делал?", context)
        self.assertIn("2026-12 — экспоненциальное сглаживание Holt", answer.message)
        self.assertIn("2027-01 — ARIMA(1,1,0)", answer.message)
        resolved, answer = resolve_followup("Поищи в интернете цены на сегодня", context)
        self.assertTrue(resolved.endswith(" Brent"))
        self.assertIsNone(answer)
        self.assertEqual(resolve_followup("Цена газа сегодня", context)[0], "Цена газа сегодня")
        self.assertEqual(resolve_followup("Сколько стоит WTI сегодня?", context)[0], "Сколько стоит WTI сегодня?")
        with patch("analyst.telegram_bot.monotonic", return_value=context["time"] + 1801):
            self.assertEqual(resolve_followup("цены сегодня", context)[0], "цены сегодня")

    def test_long_responses_keep_numbered_source_links(self):
        evidence = Evidence("report", "STEO", "2024-01-09", "https://example.com/jan.pdf#page=3", "Excerpt.")
        parts = format_answer(AgentAnswer("🛢" * 2500, ("reports",), (evidence,), response_mode="model"))
        self.assertTrue(all(len(part.encode("utf-16-le")) // 2 <= 4096 for part in parts))
        self.assertIn("[1] STEO", "\n".join(parts))
        self.assertIn(evidence.locator, "\n".join(parts))

    def test_forecast_includes_intervals_and_source(self):
        forecast = {"method": "naive", "as_of": "2025-12-01", "source": "https://example.com/series",
                    "points": [{"month": "2026-01-01", "value": 62.54, "lower": 53.27, "upper": 71.03}]}
        parts = format_answer(AgentAnswer("Исторический прогноз.", ("forecast",), forecast=forecast))
        self.assertIn("2026-01: 62.54 (90%: 53.27–71.03)", parts[0])
        self.assertIn(forecast["source"], parts[0])
