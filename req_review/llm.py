"""Клиент LLM: Gemini, OpenAI-совместимые API, Anthropic, Ollama — через REST.

Все вызовы возвращают JSON-объект. Есть повторы при 429/5xx с учётом
Retry-After и retryDelay Gemini, пауза между запросами и запись трассы.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import Settings


class LLMError(RuntimeError):
    pass


class LLMTruncated(LLMError):
    """Ответ обрезан по лимиту токенов — пакет нужно уменьшить."""


@dataclass
class LLMStats:
    calls: int = 0
    http_requests: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse_json(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("в ответе нет JSON-объекта")
        data = json.loads(t[a:b + 1])
    if isinstance(data, list):
        data = {"items": data}
    if not isinstance(data, dict):
        raise ValueError("ответ не является JSON-объектом")
    return data


class LLMClient:
    def __init__(self, settings: Settings, trace_dir: str | Path | None = None):
        self.s = settings
        self.stats = LLMStats()
        self.trace_dir = Path(trace_dir) if trace_dir else None
        if self.trace_dir:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
        self._last_request = 0.0
        self._openai_json_mode = True
        self._session = requests.Session()

    @property
    def provider(self) -> str:
        return self.s.provider

    @property
    def model(self) -> str:
        return self.s.model

    def describe(self) -> str:
        t = "по умолчанию модели" if self.s.temperature is None else f"{self.s.temperature:g}"
        return f"{self.s.title} · `{self.s.model}` (temperature: {t})"

    # ------------------------------------------------------------------ public
    def complete_json(self, system: str, user: str, tag: str = "call") -> dict:
        self.stats.calls += 1
        t0 = time.time()
        suffix, last_err = "", None
        try:
            for attempt in range(3):
                text = self._complete(system, user + suffix)
                self._trace(tag, attempt, system, user + suffix, text)
                try:
                    return parse_json(text)
                except ValueError as e:
                    last_err = e
                    _log(f"    ответ модели не разобран как JSON ({e}), повтор {attempt + 1}/2")
                    suffix = ("\n\nВНИМАНИЕ: предыдущий ответ не был корректным JSON. Верни только один "
                              "JSON-объект по схеме, без Markdown и текста вокруг.")
            raise LLMError(f"Модель трижды вернула некорректный JSON: {last_err}")
        finally:
            self.stats.seconds += time.time() - t0

    def list_models(self) -> list[str]:
        s = self.s
        if s.provider == "gemini":
            data = self._get(f"{s.base_url}/v1beta/models?pageSize=1000", {"x-goog-api-key": s.api_key})
            return sorted(m["name"].removeprefix("models/") for m in data.get("models", [])
                          if "generateContent" in m.get("supportedGenerationMethods", []))
        if s.provider == "openai":
            data = self._get(f"{s.base_url}/models", {"Authorization": f"Bearer {s.api_key}"})
            return sorted(m["id"] for m in data.get("data", []))
        if s.provider == "anthropic":
            data = self._get(f"{s.base_url}/v1/models?limit=100",
                             {"x-api-key": s.api_key, "anthropic-version": "2023-06-01"})
            return [m["id"] for m in data.get("data", [])]
        data = self._get(f"{s.base_url}/api/tags", {})
        return sorted(m["name"] for m in data.get("models", []))

    # --------------------------------------------------------------- providers
    def _complete(self, system: str, user: str) -> str:
        return getattr(self, f"_call_{self.s.provider}")(system, user)

    def _call_gemini(self, system: str, user: str) -> str:
        s = self.s
        gen: dict = {"responseMimeType": "application/json", "maxOutputTokens": s.max_output_tokens}
        if s.temperature is not None:
            gen["temperature"] = s.temperature
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": gen}
        data = self._post(f"{s.base_url}/v1beta/models/{s.model}:generateContent",
                          {"x-goog-api-key": s.api_key}, body)
        usage = data.get("usageMetadata", {})
        self.stats.input_tokens += usage.get("promptTokenCount", 0) or 0
        self.stats.output_tokens += (usage.get("candidatesTokenCount", 0) or 0) + (usage.get("thoughtsTokenCount", 0) or 0)
        cands = data.get("candidates") or []
        if not cands:
            raise LLMError(f"Gemini не вернул ответ: {data.get('promptFeedback') or data}")
        cand = cands[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        if cand.get("finishReason") == "MAX_TOKENS":
            raise LLMTruncated("ответ Gemini обрезан по лимиту maxOutputTokens")
        if not text.strip():
            raise LLMError(f"Gemini вернул пустой ответ (finishReason={cand.get('finishReason')})")
        return text

    def _call_openai(self, system: str, user: str) -> str:
        s = self.s
        body: dict = {"model": s.model, "messages": [{"role": "system", "content": system},
                                                     {"role": "user", "content": user}]}
        if self._openai_json_mode:
            body["response_format"] = {"type": "json_object"}
        if s.temperature is not None and not re.match(r"^(o\d|gpt-5)", s.model):
            body["temperature"] = s.temperature
        try:
            data = self._post(f"{s.base_url}/chat/completions", {"Authorization": f"Bearer {s.api_key}"}, body)
        except LLMError as e:
            if self._openai_json_mode and "response_format" in str(e):
                self._openai_json_mode = False
                return self._call_openai(system, user)
            raise
        usage = data.get("usage") or {}
        self.stats.input_tokens += usage.get("prompt_tokens", 0) or 0
        self.stats.output_tokens += usage.get("completion_tokens", 0) or 0
        choice = (data.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            raise LLMTruncated("ответ обрезан по лимиту токенов")
        return (choice.get("message") or {}).get("content") or ""

    def _call_anthropic(self, system: str, user: str) -> str:
        s = self.s
        body: dict = {"model": s.model, "max_tokens": min(s.max_output_tokens, 16000), "system": system,
                      "messages": [{"role": "user", "content": user}]}
        if s.temperature is not None:
            body["temperature"] = s.temperature
        data = self._post(f"{s.base_url}/v1/messages",
                          {"x-api-key": s.api_key, "anthropic-version": "2023-06-01"}, body)
        usage = data.get("usage") or {}
        self.stats.input_tokens += usage.get("input_tokens", 0) or 0
        self.stats.output_tokens += usage.get("output_tokens", 0) or 0
        if data.get("stop_reason") == "max_tokens":
            raise LLMTruncated("ответ обрезан по лимиту max_tokens")
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")

    def _call_ollama(self, system: str, user: str) -> str:
        s = self.s
        options: dict = {"num_ctx": s.num_ctx}
        if s.temperature is not None:
            options["temperature"] = s.temperature
        body = {"model": s.model, "stream": False, "format": "json", "options": options,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        data = self._post(f"{s.base_url}/api/chat", {}, body)
        self.stats.input_tokens += data.get("prompt_eval_count", 0) or 0
        self.stats.output_tokens += data.get("eval_count", 0) or 0
        if data.get("done_reason") == "length":
            raise LLMTruncated("ответ обрезан по лимиту контекста")
        return (data.get("message") or {}).get("content") or ""

    # -------------------------------------------------------------------- http
    def _throttle(self) -> None:
        wait = self.s.min_interval - (time.time() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.time()

    def _get(self, url: str, headers: dict) -> dict:
        try:
            r = self._session.get(url, headers=headers, timeout=60)
        except requests.RequestException as e:
            raise LLMError(f"Сетевая ошибка: {e}") from e
        if r.status_code != 200:
            raise LLMError(self._explain(r))
        return r.json()

    def _post(self, url: str, headers: dict, body: dict) -> dict:
        headers = {"Content-Type": "application/json", **headers}
        err = ""
        for attempt in range(self.s.max_retries + 1):
            self._throttle()
            self.stats.http_requests += 1
            try:
                r = self._session.post(url, headers=headers, json=body, timeout=self.s.timeout)
            except requests.RequestException as e:
                err, delay = f"сетевая ошибка: {e.__class__.__name__}", self._backoff(attempt)
            else:
                if r.status_code == 200:
                    try:
                        return r.json()
                    except ValueError:
                        err, delay = "ответ сервера не JSON", self._backoff(attempt)
                elif r.status_code in RETRY_STATUS:
                    self._fail_on_daily_quota(r)
                    err, delay = f"HTTP {r.status_code}", self._retry_delay(r, attempt)
                else:
                    raise LLMError(self._explain(r))
            if attempt >= self.s.max_retries:
                break
            self.stats.retries += 1
            _log(f"    {err}; повтор через {delay:.0f} с ({attempt + 1}/{self.s.max_retries})")
            time.sleep(delay)
        raise LLMError(f"Запрос к LLM не удался после {self.s.max_retries} повторов: {err}")

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(90.0, 4.0 * (2 ** attempt)) + random.uniform(0, 2)

    def _retry_delay(self, r: requests.Response, attempt: int) -> float:
        ra = r.headers.get("Retry-After")
        if ra:
            try:
                return min(120.0, float(ra)) + 1
            except ValueError:
                pass
        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', r.text)
        if m:
            return min(120.0, float(m.group(1))) + 2
        return self._backoff(attempt)

    @staticmethod
    def _fail_on_daily_quota(r: requests.Response) -> None:
        if r.status_code == 429 and re.search(r"PerDay|per day|daily", r.text, re.I) \
                and not re.search(r"PerMinute|per minute", r.text, re.I):
            raise LLMError("Исчерпана дневная квота бесплатного тарифа. Подождите сброса квоты, "
                           "выберите другую модель (GEMINI_MODEL) или другой ключ.\n" + r.text[:500])

    def _explain(self, r: requests.Response) -> str:
        try:
            payload = r.json()
            msg = (payload.get("error") or {}).get("message") if isinstance(payload.get("error"), dict) \
                else payload.get("error") or payload.get("message")
        except ValueError:
            msg = None
        msg = str(msg or r.text[:500]).strip().rstrip(".")
        hint = ""
        if r.status_code in (401, 403) or "api key" in msg.lower():
            hint = " Проверьте API-ключ в .env."
        elif r.status_code == 404:
            hint = (f" Модель `{self.s.model}` недоступна. Список доступных: "
                    f"python -m req_review --list-models")
        elif r.status_code == 400 and "model" in str(msg).lower():
            hint = " Проверьте имя модели: python -m req_review --list-models"
        return f"HTTP {r.status_code} от {self.s.title}: {msg}.{hint}"

    def _trace(self, tag: str, attempt: int, system: str, user: str, response: str) -> None:
        if not self.trace_dir:
            return
        name = f"{self.stats.calls:03d}-{re.sub(r'[^A-Za-z0-9_-]+', '_', tag)}-{attempt}.json"
        (self.trace_dir / name).write_text(json.dumps(
            {"provider": self.s.provider, "model": self.s.model, "system": system, "user": user,
             "response": response}, ensure_ascii=False, indent=1), encoding="utf-8")
