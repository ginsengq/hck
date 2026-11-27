"""Тесты настроек (.env) и всех провайдеров LLM без сети.

Запуск: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from req_review.config import ConfigError, load_settings
from req_review.llm import LLMClient, LLMTruncated

from test_llm import _Resp, _settings


class SettingsTests(unittest.TestCase):
    def load(self, env: dict, **kw):
        with tempfile.TemporaryDirectory() as t:
            empty = Path(t) / ".env"
            empty.write_text("", encoding="utf-8")
            with mock.patch.dict(os.environ, env, clear=True):
                return load_settings(env_file=str(empty), **kw)

    def test_provider_autodetect_and_gemini3_temperature(self):
        s = self.load({"GEMINI_API_KEY": "k"})
        self.assertEqual((s.provider, s.model, s.temperature), ("gemini", "gemini-3.8-flash", None))
        self.assertIn("gemini-3-flash-preview", s.fallback_models)
        self.assertEqual(self.load({"GEMINI_API_KEY": "k", "GEMINI_MODEL": "gemini-2.5-flash"}).temperature, 0.0)
        self.assertEqual(self.load({"GEMINI_API_KEY": "k", "LLM_TEMPERATURE": "0.2"}).temperature, 0.2)
        s = self.load({"ANTHROPIC_API_KEY": "k", "LLM_FALLBACK_MODELS": ""})
        self.assertEqual((s.provider, s.fallback_models), ("anthropic", []))

    def test_placeholder_key_and_bad_values_are_rejected(self):
        with self.assertRaisesRegex(ConfigError, "Не найден ключ"):
            self.load({"GEMINI_API_KEY": "your_gemini_api_key_here"})   # значение из .env.example
        with self.assertRaisesRegex(ConfigError, "Неизвестный провайдер"):
            self.load({"LLM_PROVIDER": "skynet"})
        with self.assertRaisesRegex(ConfigError, "числом"):
            self.load({"GEMINI_API_KEY": "k", "LLM_TIMEOUT": "быстро"})
        with self.assertRaisesRegex(ConfigError, "диапазоне"):
            self.load({"GEMINI_API_KEY": "k", "LLM_TIMEOUT": "0"})
        with self.assertRaisesRegex(ConfigError, "диапазоне"):
            self.load({"GEMINI_API_KEY": "k", "LLM_CONCURRENCY": "-3"})

    def test_api_key_never_goes_over_plain_http(self):
        with self.assertRaisesRegex(ConfigError, "HTTPS"):
            self.load({"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": "http://llm.example.com/v1"})
        s = self.load({"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": "http://localhost:8000/v1"})  # vLLM рядом
        self.assertEqual(s.base_url, "http://localhost:8000/v1")
        s = self.load({"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "qwen2.5:14b"})               # без ключа
        self.assertEqual((s.provider, s.api_key), ("ollama", None))


class _Recorder:
    def __init__(self, response: _Resp):
        self.response, self.calls = response, []

    def post(self, url, headers=None, json=None, timeout=None):  # noqa: A002
        self.calls.append((url, headers, json))
        return self.response


class ProviderTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(LLMClient, "_session", new_callable=mock.PropertyMock)
        self.session = p.start()
        self.addCleanup(p.stop)

    def call(self, provider: str, response: dict, **kw):
        s = _settings(provider=provider, model="m1", fallback_models=[], fast_models=[], base_url="https://api.test",
                      temperature=0.0, **kw)
        rec = _Recorder(_Resp(200, response))
        self.session.return_value = rec
        c = LLMClient(s)
        out = c.complete_json("SYS", "USER", tag="check_1", schema={"type": "object"}, effort="low")
        return out, rec.calls[0], c.stats

    def test_openai_compatible(self):
        out, (url, headers, body), st = self.call("openai", {
            "choices": [{"message": {"content": json.dumps({"ok": 1})}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 40}}})
        self.assertEqual(out, {"ok": 1})
        self.assertEqual((url, headers["Authorization"]), ("https://api.test/chat/completions", "Bearer key"))
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual((st.input_tokens, st.cached_tokens, st.output_tokens), (50, 40, 7))

    def test_anthropic_caches_system_prompt(self):
        out, (url, headers, body), st = self.call("anthropic", {
            "content": [{"type": "text", "text": json.dumps({"ok": 2})}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 5}})
        self.assertEqual(out, {"ok": 2})
        self.assertEqual((url, headers["x-api-key"]), ("https://api.test/v1/messages", "key"))
        self.assertEqual(body["system"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual((st.input_tokens, st.cached_tokens), (100, 90))

    def test_ollama_local(self):
        out, (url, headers, body), _ = self.call("ollama", {
            "message": {"content": json.dumps({"ok": 3})}, "done_reason": "stop", "prompt_eval_count": 5})
        self.assertEqual(out, {"ok": 3})
        self.assertEqual((url, headers.get("Authorization")), ("https://api.test/api/chat", None))
        self.assertEqual(body["format"], {"type": "object"})

    def test_gemini_key_in_header_not_url(self):
        out, (url, headers, body), _ = self.call("gemini", {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"ok": 4})}]}, "finishReason": "STOP"}]})
        self.assertEqual(out, {"ok": 4})
        self.assertNotIn("key", url.split("?")[-1] if "?" in url else "")
        self.assertEqual(headers["x-goog-api-key"], "key")
        self.assertEqual(body["generationConfig"]["responseJsonSchema"], {"type": "object"})

    def test_truncation_is_detected_for_every_provider(self):
        cases = {
            "openai": {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]},
            "anthropic": {"content": [{"type": "text", "text": "{"}], "stop_reason": "max_tokens"},
            "ollama": {"message": {"content": "{"}, "done_reason": "length"},
            "gemini": {"candidates": [{"content": {"parts": [{"text": "{"}]}, "finishReason": "MAX_TOKENS"}]},
        }
        for provider, payload in cases.items():
            with self.subTest(provider), self.assertRaises(LLMTruncated):
                self.call(provider, payload)


if __name__ == "__main__":
    unittest.main()
