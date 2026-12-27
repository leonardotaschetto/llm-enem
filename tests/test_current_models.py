"""Offline tests for current-model routing and request parameters.

No network or API keys: a fake client records what would be sent.
Run from the repository root with: python -m unittest discover -s tests
"""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "code"))

from chat_completion_wrapper import ChatCompletionWrapper  # noqa: E402
from evaluator import (  # noqa: E402
    CURRENT_MODELS,
    DEFAULT_MODELS,
    get_llm,
    parse_model,
    report_filename,
)


class FakeClient:
    def __init__(self, content="Resposta: A."):
        self.calls = []
        self._content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self._content),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            model="gpt-6-luna",
        )


class ParseModelTest(unittest.TestCase):
    def test_bare_openai_models(self):
        self.assertEqual(parse_model("gpt-6.2-sol"), ("openai", "gpt-6.2-sol"))
        self.assertEqual(parse_model("gpt-6-luna"), ("openai", "gpt-6-luna"))

    def test_bare_maritaca_models(self):
        self.assertEqual(parse_model("S5"), ("maritaca", "S5"))
        self.assertEqual(parse_model("S5-nano"), ("maritaca", "S5-nano"))
        self.assertEqual(parse_model("sabia-4"), ("maritaca", "sabia-4"))

    def test_bare_deepseek_models(self):
        self.assertEqual(parse_model("deepseek-flash"), ("deepseek", "deepseek-flash"))
        self.assertEqual(parse_model("deepseek-v4-pro"), ("deepseek", "deepseek-v4-pro"))

    def test_explicit_provider(self):
        self.assertEqual(parse_model("maritaca:S5"), ("maritaca", "S5"))
        self.assertEqual(parse_model("openai:gpt-6.3-astra"), ("openai", "gpt-6.3-astra"))
        self.assertEqual(parse_model("deepseek:deepseek-flash"), ("deepseek", "deepseek-flash"))

    def test_unknown_provider(self):
        with self.assertRaises(ValueError):
            parse_model("acme:model-1")

    def test_defaults_are_current(self):
        for model in DEFAULT_MODELS:
            self.assertIn(model, CURRENT_MODELS)
        self.assertNotIn("gpt-3.5-turbo-0613", CURRENT_MODELS)
        self.assertNotIn("gpt-4-0613", CURRENT_MODELS)


class GetLlmTest(unittest.TestCase):
    def test_openai_routing_and_reasoning(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            llm = get_llm("gpt-6.2-sol")
        self.assertEqual(llm.model, "gpt-6.2-sol")
        self.assertIsNone(llm.base_url)
        self.assertEqual(llm.reasoning_effort, "medium")

    def test_maritaca_routing_and_reasoning(self):
        with mock.patch.dict(os.environ, {"MARITACA_API_KEY": "test-key"}):
            llm = get_llm("S5")
        self.assertEqual(llm.model, "S5")
        self.assertEqual(llm.base_url, "https://chat.maritaca.ai/api")
        self.assertEqual(llm.reasoning_effort, "medium")

    def test_deepseek_routing_and_effort_translation(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}):
            llm = get_llm("deepseek-flash")
            pro = get_llm("deepseek-v4-pro", reasoning_effort="max")
        self.assertEqual(llm.model, "deepseek-flash")
        self.assertEqual(llm.base_url, "https://api.deepseek.com")
        # DeepSeek has no "medium": it maps to "high" (its default).
        self.assertEqual(llm.reasoning_effort, "high")
        self.assertEqual(pro.reasoning_effort, "max")
        # DeepSeek kept the legacy output-cap field name.
        self.assertEqual(llm.max_tokens_field, "max_tokens")

    def test_reasoning_effort_dropped_for_non_reasoning_model(self):
        with mock.patch.dict(os.environ, {"MARITACA_API_KEY": "test-key"}):
            llm = get_llm("sabia-4")
        self.assertIsNone(llm.reasoning_effort)

    def test_missing_key_names_the_env_var(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "MARITACA_API_KEY"):
                get_llm("S5")


class WrapperRequestTest(unittest.TestCase):
    def test_current_request_parameters(self):
        client = FakeClient()
        llm = ChatCompletionWrapper(
            model="gpt-6.2-sol", log=False, reasoning_effort="medium", client=client
        )
        llm.new_session()
        self.assertEqual(llm("Qual é a resposta?"), "Resposta: A.")

        self.assertEqual(llm.last_usage.total_tokens, 15)
        self.assertEqual(llm.last_finish_reason, "stop")
        self.assertEqual(llm.last_model, "gpt-6-luna")

        (call,) = client.calls
        self.assertEqual(call["model"], "gpt-6.2-sol")
        self.assertEqual(call["reasoning_effort"], "medium")
        # Reasoning tokens count against the cap, so it must leave room
        # beyond the visible answer.
        self.assertGreaterEqual(call["max_completion_tokens"], 4096)
        # Parameters current reasoning models reject must not be sent.
        for legacy in ("max_tokens", "temperature", "top_p",
                       "frequency_penalty", "presence_penalty", "request_timeout"):
            self.assertNotIn(legacy, call)

    def test_deepseek_request_parameters(self):
        client = FakeClient()
        llm = ChatCompletionWrapper(
            model="deepseek-flash",
            log=False,
            reasoning_effort="high",
            max_tokens_field="max_tokens",
            client=client,
        )
        llm.new_session()
        self.assertEqual(llm("Qual é a resposta?"), "Resposta: A.")

        (call,) = client.calls
        self.assertEqual(call["model"], "deepseek-flash")
        self.assertEqual(call["reasoning_effort"], "high")
        self.assertGreaterEqual(call["max_tokens"], 4096)
        self.assertNotIn("max_completion_tokens", call)
        self.assertNotIn("temperature", call)

    def test_empty_answer_is_a_clear_error(self):
        llm = ChatCompletionWrapper(model="S5", log=False, client=FakeClient(content=None))
        llm.new_session()
        with self.assertRaisesRegex(RuntimeError, "empty answer"):
            llm("Qual é a resposta?")


class ReportFilenameTest(unittest.TestCase):
    def test_provider_spec_is_sanitised(self):
        self.assertEqual(
            report_filename("openai:gpt-6.2-sol", "Zero-shot"),
            "openai-gpt-6.2-sol_enem_2022_0_shot.json",
        )

    def test_legacy_names_unchanged(self):
        self.assertEqual(
            report_filename("gpt-4-0613", "Zero-shot"),
            "gpt-4-0613_enem_2022_0_shot.json",
        )
        self.assertEqual(
            report_filename("MariTalk", "Few-shot"),
            "MariTalk_enem_2022_3_shot.json",
        )


if __name__ == "__main__":
    unittest.main()
