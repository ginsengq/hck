"""Тесты клиента LLM без сети: цепочка моделей, предохранитель, hedging, откат схемы, кэш.

Запуск: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from unittest import mock

import requests

from req_review.config import Settings
from req_review.llm import LLMClient, LLMError


def _settings(**kw) -> Settings:
    s = Settings("gemini", "main", "key", "http://gemini.test", None, 1, 0.0, 5, 1000, 1000, None,
                 fallback_models=["backup"], fast_models=["lite"], hedge_after=0.0, concurrency=2)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


class _Resp:
    def __init__(self, status: int, payload: dict | None = None, text: str = ""):
        self.status_code = status
        self._payload = payload
        self.text = text or json.dumps(payload or {})
        self.headers: dict = {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def _ok(obj: dict) -> _Resp:
    return _Resp(200, {"candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}, "finishReason": "STOP"}],
                       "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5,
                                         "cachedContentTokenCount": 4, "thoughtsTokenCount": 2}})


class FakeHTTP:
    """Ответы по имени модели из URL: callable(body) -> _Resp или исключение."""

    def __init__(self, script: dict):
        self.script = script
        self.calls: list[tuple[str, dict]] = []
        self.lock = threading.Lock()

    def post(self, url, headers=None, json=None, timeout=None):  # noqa: A002
        model = url.rsplit("/", 1)[-1].split(":")[0]
        with self.lock:
            self.calls.append((model, json))
        action = self.script[model]
        return action(json) if callable(action) else action


class ChainTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(LLMClient, "_session", new_callable=mock.PropertyMock)
        self.session = p.start()
        self.addCleanup(p.stop)

    def run_with(self, script, **kw):
        c = LLMClient(_settings(**kw))
        http = FakeHTTP(script)
        self.session.return_value = http
        return c, http

    def test_fallback_on_503_and_circuit_breaker(self):
        c, http = self.run_with({"main": _Resp(503, text="overloaded"), "backup": _ok({"a": 1})})
        self.assertEqual(c.complete_json("s", "u", tag="check_1"), {"a": 1})
        self.assertEqual(c.stats.by_model["backup"], 1)
        self.assertEqual(c.stats.fallbacks, 1)
        # основная модель «остывает» — следующий запрос сразу идёт на резерв
        c.complete_json("s", "u2", tag="check_2")
        self.assertEqual([m for m, _ in http.calls], ["main", "backup", "backup"])
        self.assertEqual(c.stats.cached_tokens, 8)

    def test_fast_stage_uses_fast_models_first(self):
        c, http = self.run_with({"lite": _ok({"x": 1}), "main": _ok({"x": 2})})
        self.assertEqual(c.complete_json("s", "u", tag="extract_1", fast=True), {"x": 1})
        self.assertEqual(http.calls[0][0], "lite")

    def test_hedging_takes_first_answer(self):
        def slow(body):
            time.sleep(1.5)
            return _ok({"from": "main"})
        c, http = self.run_with({"main": slow, "backup": _ok({"from": "backup"})}, hedge_after=0.2)
        t = time.time()
        self.assertEqual(c.complete_json("s", "u", tag="set"), {"from": "backup"})
        self.assertLess(time.time() - t, 1.2)
        self.assertEqual(c.stats.hedges, 1)

    def test_hedging_never_downgrades_analytical_stage_to_lite(self):
        def slow(body):
            time.sleep(0.8)
            return _ok({"from": "main"})
        c, http = self.run_with({"main": slow, "backup": _Resp(503, text="overloaded"), "lite": _ok({"from": "lite"})},
                                hedge_after=0.1)
        self.assertEqual(c.complete_json("s", "u", tag="check_1"), {"from": "main"})
        self.assertNotIn("lite", [m for m, _ in http.calls])

    def test_lite_is_last_resort_after_real_errors(self):
        c, http = self.run_with({"main": _Resp(503, text="x"), "backup": _Resp(503, text="x"),
                                 "lite": _ok({"from": "lite"})})
        self.assertEqual(c.complete_json("s", "u", tag="check_1"), {"from": "lite"})
        self.assertEqual([m for m, _ in http.calls], ["main", "backup", "lite"])

    def test_daily_quota_marks_alias_owner_dead(self):
        quota = _Resp(429, text="Quota exceeded for metric: generate_content_free_tier_requests, limit: 20, "
                                "model: main, description: Generate content requests per day limit exceeded")
        c, http = self.run_with({"alias": quota, "main": _ok({"from": "main"}), "backup": _ok({"from": "backup"})},
                                model="alias", fallback_models=["main", "backup"])
        self.assertEqual(c.complete_json("s", "u", tag="check_1"), {"from": "backup"})
        self.assertEqual([m for m, _ in http.calls], ["alias", "backup"])  # «main» с той же квотой пропущен

    def test_schema_rejected_falls_back_to_plain_json(self):
        def main(body):
            if "responseJsonSchema" in body["generationConfig"]:
                return _Resp(400, {"error": {"message": "Unknown field responseJsonSchema"}})
            return _ok({"ok": True})
        c, http = self.run_with({"main": main, "backup": _ok({"ok": False})}, fallback_models=[])
        self.assertEqual(c.complete_json("s", "u", tag="check_1", schema={"type": "object"}), {"ok": True})
        self.assertIn("main", c._no_schema)

    def test_minimal_thinking_downgraded_to_low(self):
        def main(body):
            level = body["generationConfig"].get("thinkingConfig", {}).get("thinkingLevel")
            if level == "minimal":
                return _Resp(400, {"error": {"message": "thinking level minimal is not supported"}})
            return _ok({"level": level})
        c, _ = self.run_with({"gemini-3.8-flash": main}, model="gemini-3.8-flash", fallback_models=[])
        self.assertEqual(c.complete_json("s", "u", tag="verify_1", effort="minimal"), {"level": "low"})
        self.assertEqual(c._effort_fix[("gemini-3.8-flash", "minimal")], "low")

    def test_auth_error_is_fatal(self):
        c, _ = self.run_with({"main": _Resp(401, {"error": {"message": "API key not valid"}}),
                              "backup": _ok({})})
        with self.assertRaises(LLMError) as cm:
            c.complete_json("s", "u", tag="check_1")
        self.assertIn("API-ключ", str(cm.exception))

    def test_network_errors_exhaust_chain(self):
        def boom(body):
            raise requests.ConnectionError("down")
        c, http = self.run_with({"main": boom, "backup": boom, "lite": boom}, max_retries=0)
        with self.assertRaises(LLMError):
            c.complete_json("s", "u", tag="check_1")
        # быстрые модели — последний резерв аналитических этапов
        self.assertEqual([m for m, _ in http.calls], ["main", "backup", "lite"])

    def test_disk_cache(self):
        with tempfile.TemporaryDirectory() as d:
            c, http = self.run_with({"main": _ok({"v": 1})})
            c.cache_dir = __import__("pathlib").Path(d)
            c.complete_json("s", "u", tag="check_1")
            c2 = LLMClient(_settings(), cache_dir=d)
            self.assertEqual(c2.complete_json("s", "u", tag="check_1"), {"v": 1})
            self.assertEqual(c2.stats.disk_cache_hits, 1)
            self.assertEqual(c2.stats.by_model.total(), 0)
            self.assertEqual(len(http.calls), 1)


if __name__ == "__main__":
    unittest.main()
