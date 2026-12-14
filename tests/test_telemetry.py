from contextlib import contextmanager
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from analyst.agent import build_agent, run_agent
from analyst.telemetry import invoke_model


CONFIG = {"LANGFUSE_BASE_URL": "http://localhost:3001",
          "LANGFUSE_PUBLIC_KEY": "test-public", "LANGFUSE_SECRET_KEY": "test-secret"}


class TelemetryTests(unittest.TestCase):
    def test_generation_exports_usage_without_prompt_or_response(self):
        client, span = Mock(), Mock()

        @contextmanager
        def start(**kwargs):
            yield span

        client.start_as_current_observation.side_effect = start
        module = SimpleNamespace(get_client=lambda: client)
        model = Mock()
        model.invoke.return_value = {"parsed": {"answer": "PRIVATE_ANSWER"},
                                     "raw": SimpleNamespace(usage_metadata={"input_tokens": 10,
                                                                           "output_tokens": 2})}
        with patch.dict(os.environ, CONFIG), patch.dict(sys.modules, {"langfuse": module}):
            invoke_model(model, ["PRIVATE_QUESTION"], name="synthesize", model_name="test")
        span.update.assert_called_once_with(usage_details={"input": 10, "output": 2})
        call = repr(client.mock_calls) + repr(span.mock_calls)
        self.assertNotIn("PRIVATE_", call)
        self.assertNotIn("test-secret", call)

    def test_telemetry_failures_do_not_stop_the_agent(self):
        module = SimpleNamespace(get_client=Mock(side_effect=RuntimeError("unavailable")))
        with patch.dict(os.environ, CONFIG), patch.dict(sys.modules, {"langfuse": module}):
            answer = run_agent("Спрогнозируй Brent на 2 месяца на 2025-12-01", build_agent(Mock()))
        self.assertEqual(len(answer.forecast["points"]), 2)
