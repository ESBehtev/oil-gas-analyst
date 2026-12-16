import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from analyst.agent import AgentAnswer
from analyst.review_queue import enqueue_review
from analyst.skills import SKILLS, select
from scripts.mcp_demo import connect


class SkillTests(unittest.TestCase):
    def test_scoped_review(self):
        q = "Сравни январский и июньский отчёты EIA за 2025 год"
        answer = AgentAnswer("Сравнение", ("reports",))
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"OUROBOROS_REVIEW_QUEUE": folder}):
            enqueue_review(q, answer)
            job = json.loads(next(Path(folder).glob("*.pending.json")).read_text())
        skill, = job["skills"]
        self.assertEqual(skill["name"], "compare-reports")
        self.assertEqual(skill["version"], SKILLS["compare-reports"].version)
        self.assertIn("единицы", skill["criteria"])

    def test_selection(self):
        self.assertEqual(select("Привет", ()), [])
        self.assertEqual([s.name for s in select("Спрос на нефть", ("reports", "web"))],
                         ["report-research", "market-update"])
        self.assertEqual(select("Brent", ("forecast",))[0].name, "brent-forecast")


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_stdio(self):
        async with connect() as client:
            prompts = await client.list_prompts()
            tools = (await client.list_tools()).tools
            self.assertEqual({t.name for t in tools},
                             {"search_reports", "compare_reports", "market_update", "forecast_brent"})
            self.assertTrue(all(t.annotations.readOnlyHint for t in tools))
            catalog = json.loads((await client.read_resource("analyst://skills/catalog")).contents[0].text)
            self.assertEqual(set(catalog), {p.name for p in prompts.prompts})
            for name in catalog:
                prompt = await client.get_prompt(name)
                self.assertEqual(prompt.messages[0].content.text, SKILLS[name].instructions)
            for name, args in [("forecast_brent", {"horizon": 4}),
                               ("forecast_brent", {"horizon": 2, "as_of": "2025-01-15"}),
                               ("compare_reports", {"question": "Что пишет EIA?"}),
                               ("market_update", {"question": " "}),
                               ("search_reports", {"question": "x"*2001})]:
                result = await client.call_tool(name, args)
                self.assertTrue(result.isError, name)
            result = await client.call_tool("forecast_brent", {"horizon": 2, "as_of": "2025-01-01"})
            self.assertFalse(result.isError)
            points = result.structuredContent["points"]
            self.assertEqual([p["month"] for p in points], ["2025-02-01", "2025-03-01"])
            self.assertTrue(all(p["lower"] <= p["value"] <= p["upper"] for p in points))
