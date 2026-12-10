from decimal import Decimal
import json
import unittest

from scripts.aitunnel_bridge import convert_event, convert_usage


class AITunnelBillingTests(unittest.TestCase):
    def test_keeps_ruble_amount_and_converts_cost_to_dollars(self):
        document = {"usage": {"cost_rub": 1.95, "cost": 1.95, "prompt_tokens": 78663}}
        usage = convert_usage(document, Decimal("83.7995"))["usage"]
        self.assertAlmostEqual(usage["cost"], 0.02327, places=5)
        self.assertEqual(usage["cost_rub"], 1.95)
        self.assertEqual(usage["prompt_tokens"], 78663)

    def test_stream_keeps_framing_and_converts_terminal_response(self):
        rate = Decimal("80")
        stream_line = b'data: {"type":"response.completed","response":{"usage":{"cost":4}}}\n'
        event = json.loads(convert_event(stream_line, rate)[5:])
        self.assertEqual(event["response"]["usage"]["cost"], 0.05)
        for line in (b"\n", b"event: response.completed\n", b"data: [DONE]\n"):
            self.assertEqual(convert_event(line, rate), line)

    def test_pending_cost_stays_unknown(self):
        document = {"usage": {"prompt_tokens": 380}}
        self.assertEqual(convert_usage(document, Decimal("80")), document)
        self.assertNotIn("cost", document["usage"])
