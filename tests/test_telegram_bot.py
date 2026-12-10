import unittest
from unittest.mock import Mock

from telegram import Update

from analyst.agent import AgentAnswer
from analyst.contracts import Evidence
from analyst.telegram_bot import build_application, format_answer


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
