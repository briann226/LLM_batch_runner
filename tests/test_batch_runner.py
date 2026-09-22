import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pandas as pd
from ollama import Client

import batch_llm_runner as runner


class BatchRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prompts = Path(self.tmp.name) / "prompts.csv"
        self.output = Path(self.tmp.name) / "results.csv"
        pd.DataFrame({"prompt": ["Question one?", "Question two?"]}).to_csv(self.prompts, index=False)

    def test_original_csv_contract_and_all_model_calls(self):
        first, second = Mock(return_value="First answer"), Mock(return_value="Second answer")
        with patch.dict(runner.ALL_MODELS, {"first": first, "second": second}, clear=True):
            runner.run_batch(str(self.prompts), str(self.output))
        rows = pd.read_csv(self.output)
        self.assertEqual(list(rows.columns), ["prompt", "model", "response", "latency_sec"])
        self.assertEqual(len(rows), 4)
        self.assertEqual(first.call_count, 2)
        self.assertEqual(second.call_count, 2)
        self.assertTrue((rows.latency_sec >= 0).all())

    def test_completed_response_survives_interruption(self):
        model = Mock(side_effect=["Completed", KeyboardInterrupt()])
        with patch.dict(runner.ALL_MODELS, {"test": model}, clear=True):
            with self.assertRaises(KeyboardInterrupt):
                runner.run_batch(str(self.prompts), str(self.output))
        self.assertEqual(pd.read_csv(self.output).response.tolist(), ["Completed"])

    def test_failed_response_is_saved_and_reported(self):
        model = Mock(return_value="OLLAMA_CLOUD_ERROR: unavailable")
        with patch.dict(runner.ALL_MODELS, {"test": model}, clear=True):
            with self.assertRaises(RuntimeError):
                runner.run_batch(str(self.prompts), str(self.output))
        self.assertEqual(len(pd.read_csv(self.output)), 2)

    def test_bad_input_is_rejected_before_any_requests(self):
        cases = [{"other": ["x"]}, {"prompt": [" "]}, {"prompt": ["x", "x"]}, {"prompt": []}]
        for data in cases:
            with self.subTest(data=data):
                pd.DataFrame(data).to_csv(self.prompts, index=False)
                model = Mock()
                with patch.dict(runner.ALL_MODELS, {"test": model}, clear=True):
                    with self.assertRaises(ValueError):
                        runner.run_batch(str(self.prompts), str(self.output))
                model.assert_not_called()

    def test_missing_key_has_no_network_side_effects(self):
        with patch.object(runner, "client", None), patch.dict(os.environ, {}, clear=True):
            with patch.object(runner, "Client") as factory:
                with self.assertRaisesRegex(ValueError, "OLLAMA_API_KEY"):
                    runner.call_ollama_cloud("Question", "model")
                factory.assert_not_called()

    def test_actual_sdk_serializes_original_chat_request(self):
        def respond(request):
            self.assertEqual(request.url.path, "/api/chat")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "test-model")
            self.assertEqual(payload["messages"][0]["content"], "Question")
            self.assertFalse(payload["stream"])
            return httpx.Response(200, json={"message": {"role": "assistant", "content": " Answer "}, "done": True})
        client = Client(host="https://example.invalid", transport=httpx.MockTransport(respond))
        with patch.object(runner, "client", client):
            self.assertEqual(runner.call_ollama_cloud("Question", "test-model"), "Answer")

    def test_empty_truncated_and_http_failures_are_error_entries(self):
        for response in [
            {"message": {"content": ""}},
            {"message": {"content": "Partial"}, "done_reason": "length"},
        ]:
            with patch.object(runner, "client") as client:
                client.chat.return_value = response
                self.assertTrue(runner.call_ollama_cloud("Q", "M").startswith("OLLAMA_CLOUD_ERROR:"))
        client = Client(host="https://example.invalid", transport=httpx.MockTransport(
            lambda request: httpx.Response(503, json={"error": "unavailable"})))
        with patch.object(runner, "client", client):
            self.assertTrue(runner.call_ollama_cloud("Q", "M").startswith("OLLAMA_CLOUD_ERROR:"))


if __name__ == "__main__":
    unittest.main()
