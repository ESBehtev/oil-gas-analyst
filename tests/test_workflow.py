import unittest

from analyst.demo import QUESTIONS, run_demo


class DemoTests(unittest.TestCase):
    def test_scenarios(self):
        cases = [
            (("reports",), ["report"]),
            (("reports", "web"), ["web"]),
            (("reports", "web"), ["report", "web"]),
            (("forecast",), []),
            ((), []),
        ]
        for q, (steps, sources) in zip(QUESTIONS, cases, strict=True):
            with self.subTest(question=q):
                result = run_demo(q)
                self.assertEqual(result.steps, steps)
                self.assertEqual([item.kind for item in result.evidence], sources)
                self.assertEqual(result.forecast is not None, steps == ("forecast",))

    def test_missing_data(self):
        self.assertIn("недостаточно", run_demo("Какие запасы нефти?").message)
        self.assertIsNone(run_demo("Прогноз WTI на год").forecast)

    def test_invalid_length(self):
        for question in (" ", "x" * 2001):
            with self.assertRaises(ValueError):
                run_demo(question)
