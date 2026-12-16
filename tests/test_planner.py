import unittest
from datetime import date
from decimal import Decimal
from unittest.mock import Mock

from pydantic import ValidationError

from analyst.calculator import difference
from analyst.executor import execute
from analyst.planner import ReportTask, ResearchPlan, make_plan, reconcile
from analyst.verifier import annual_value
from analyst.web import price_evidence


def task(publisher, issue="latest"):
    return ReportTask(publisher=publisher, issue=issue, query="oil demand")


def plan():
    return ResearchPlan(metric="brent", year=2025, reports=[task("EIA", "2025-01"), task("EIA", "2025-06")],
                        detail="", operation="difference", latest_brent=False)


def row(month, text):
    return dict(publisher="U.S. Energy Information Administration", title="STEO",
                date=month+"-10", text=text, locator="https://eia.gov/"+month)


class PlannerTests(unittest.TestCase):
    def test_validate(self):
        for invalid in ("2025-13", "https://example.org", "2025-00"):
            with self.assertRaises(ValidationError):
                task("EIA", invalid)
        with self.assertRaises(ValidationError):
            ResearchPlan.model_validate({**plan().model_dump(), "reports": [task("EIA")]*3})
        with self.assertRaises(ValidationError):
            task("unknown")

    def test_explicit_parts_survive_incomplete_model_plan(self):
        question = "Как изменились прогнозы EIA по средней цене Brent на 2025 год между январским и июньским отчётами 2025 года? Рассчитай изменение в долларах и процентах, объясни роль ОПЕК+ и мировых запасов в пересмотре прогноза. Отдельно найди последнюю доступную спотовую цену Brent и укажи дату наблюдения. Каждый вывод подкрепи источником."
        p = reconcile(plan(), question, date(2026, 12, 16))
        reports = Mock()
        text = "Brent crude oil price will average $%s per barrel in 2025."
        reports.snapshot.return_value = [row("2025-01", "oil demand")]*6 + [
            row("2025-01", text % 74), row("2025-06", text % 66)]
        web = Mock()
        web.search.return_value = price_evidence(b"observation_date,DCOILBRENTEU\n2026-12-01,77.00", date(2026,12,16))
        message, steps, sources = execute(p, reports, web, None, None)
        self.assertIn("-10,81%", message)
        self.assertIn("старше пяти дней", message)
        self.assertEqual(steps, ("reports","web"))
        self.assertEqual(len(sources), 3)

    def test_latest_never_substitutes_archive(self):
        p = plan()
        p.metric = "demand_level"
        p.reports = [task("EIA"), task("OPEC")]
        reports = Mock()
        reports.snapshot.return_value = [row("2001-05","oil demand"), row("2025-12","no table")]
        message, _, sources = execute(p, reports, None, None, None)
        self.assertFalse(sources)
        self.assertNotIn("2001", message)
        self.assertNotIn("Выше", message)

    def test_levels_and_changes_are_distinct(self):
        text = "4Q27 2027 2027/26 Total World 105.72 108.10 106.01 108.93 110.02 108.28 2.55"
        for metric, expected in [("demand_growth","2.55"), ("demand_level","108.28")]:
            self.assertEqual(annual_value(metric, 2027, "OPEC", text, ""), Decimal(expected))
            self.assertIsNone(annual_value(metric, 2028, "OPEC", text, ""))
        self.assertIn("не определён", difference(Decimal(0), Decimal(1), True))

    def test_two_publishers_with_independent_latest_months(self):
        p = ResearchPlan(metric="demand_level", year=2027, reports=[task("OPEC"), task("EIA")],
                         operation="difference", detail="Explain differences", latest_brent=False)
        eia = "2025 2026 2027 Petroleum and other liquid fuels consumption (a) World total ... "
        eia += "100.00 " * 12 + "104.79 102.45 104.36"
        opec = row("2026-10", "4Q27 2027 2027/26 Total World 105.72 108.10 106.01 108.93 110.02 108.28 2.55")
        opec["publisher"] = "Organization of the Petroleum Exporting Countries"
        reports = Mock()
        reports.snapshot.return_value = [row("2001-04", eia), row("2026-12", eia), opec]
        with unittest.mock.patch("analyst.executor.date") as clock:
            clock.today.return_value = date(2026, 12, 16)
            message, _, sources = execute(p, reports, None, None, None)
        self.assertEqual([s.date for s in sources], ["2026-12-10", "2026-10-10"])
        for value in ("104,36", "108,28", "+3,92", "+3,27", "+0,65"):
            self.assertIn(value, message)

    def test_fallback(self):
        model = Mock()
        model.with_structured_output.side_effect = TimeoutError
        self.assertIsNone(make_plan("Сравни отчёты EIA", model))
        self.assertIsNone(make_plan("Какая цена сегодня?", model))
        self.assertEqual(model.with_structured_output.call_count, 1)
