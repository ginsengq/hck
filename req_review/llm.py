"""Клиент LLM: Gemini, OpenAI-совместимые API, Anthropic, Ollama — через REST.

Устойчивость и задержка:
* цепочка моделей: быстрые (для механических этапов) → основная → резервные; при 503/429/таймауте
  запрос сразу уходит на следующую модель, а перегруженная модель на время выводится из ротации
  («предохранитель»); при исчерпании дневной квоты модель исключается до конца прогона;
* hedging: если модель не ответила за LLM_HEDGE_AFTER секунд, тот же запрос параллельно уходит на
  следующую модель цепочки — берётся первый ответ (лечит «хвосты» задержки при перегрузке);
* потокобезопасность и общий ограничитель частоты для параллельных этапов;
* structured output (JSON Schema) и уровень «размышлений» по этапам с автоматическим откатом,
  если конкретная модель их не поддерживает;
* телеметрия каждого вызова (модель, время, токены, кэш), трасса и дисковый кэш ответов.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import requests

from .config import Settings


class LLMError(RuntimeError):
    pass


class LLMTruncated(LLMError):
    """Ответ обрезан по лимиту токенов — пакет нужно уменьшить."""


class _Transient(Exception):
    """Временная ошибка конкретной модели: можно перейти к следующей в цепочке."""

    def __init__(self, msg: str, delay: float | None = None):
        super().__init__(msg)
        self.delay = delay


@dataclass
class CallRecord:
    tag: str
    stage: str
    started: float
    seconds: float = 0.0
    model: str = ""
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    attempts: int = 0
    hedged: int = 0
    disk_cache: bool = False
    replayed: bool = False
    ok: bool = False


@dataclass
class LLMStats:
    calls: int = 0
    http_requests: int = 0
    retries: int = 0
    hedges: int = 0
    fallbacks: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    disk_cache_hits: int = 0
    replayed: int = 0
    seconds: float = 0.0
    by_model: Counter = field(default_factory=Counter)
    records: list[CallRecord] = field(default_factory=list)


RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}
_GEMINI_BUDGET = {"minimal": 0, "low": 1024, "medium": 4096, "high": -1}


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
            raise ValueError("в ответе нет JSON-объекта") from None
        data = json.loads(t[a:b + 1])
    if isinstance(data, list):
        data = {"items": data}
    if not isinstance(data, dict):
        raise ValueError("ответ не является JSON-объектом")
    return data


class LLMClient:
    def __init__(self, settings: Settings, trace_dir: str | Path | None = None,
                 cache_dir: str | Path | None = None, replay_dir: str | Path | None = None):
        self.s = settings
        self.stats = LLMStats()
        self.replay_dir = Path(replay_dir) if replay_dir else None
        if self.replay_dir and not self.replay_dir.is_dir():
            raise LLMError(f"Папка записи прогона не найдена: {self.replay_dir}")
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        for d in (self.trace_dir, self.cache_dir):
            if d:
                d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._local = threading.local()
        self._next_slot = 0.0
        self._cooldown: dict[str, float] = {}   # модель → до какого момента не использовать
        self._fails: Counter = Counter()        # подряд неудачных ответов модели
        self._dead: set[str] = set()            # модель недоступна до конца прогона
        self._no_schema: set[str] = set()
        self._no_thinking: set[str] = set()
        self._effort_fix: dict[tuple[str, str], str] = {}
        self._openai_json_mode = True
        self._pool = ThreadPoolExecutor(max_workers=max(6, settings.concurrency * 3), thread_name_prefix="http")

    @property
    def provider(self) -> str:
        return self.s.provider

    @property
    def model(self) -> str:
        return self.s.model

    def describe(self) -> str:
        t = "по умолчанию модели" if self.s.temperature is None else f"{self.s.temperature:g}"
        return f"{self.s.title} · основная `{self.s.model}` (temperature: {t})"

    def routing(self) -> str:
        parts = []
        if self.s.fallback_models:
            parts.append("резерв: " + ", ".join(f"`{m}`" for m in self.s.fallback_models))
        if self.s.fast_models:
            parts.append("быстрые для нарезки и итога (и последний резерв): "
                         + ", ".join(f"`{m}`" for m in self.s.fast_models))
        return "; ".join(parts) or "одна модель на все этапы"

    # ------------------------------------------------------------------ public
    def complete_json(self, system: str, user: str, tag: str = "call", *, schema: dict | None = None,
                      effort: str | None = None, fast: bool = False) -> dict:
        stage = tag.split("_", 1)[0]
        rec = CallRecord(tag=tag, stage=stage, started=time.time())
        with self._lock:
            if self.s.max_calls and self.stats.calls >= self.s.max_calls:
                # предохранитель от «сжигания» квоты и денег: дальше — без модели
                raise LLMError(f"исчерпана квота прогона: --max-calls {self.s.max_calls}")
            self.stats.calls += 1
            self.stats.records.append(rec)
        if self.replay_dir:
            return self._replay(tag, rec)
        chain = self.s.chain(fast)
        # для аналитических этапов быстрые модели — только последний резерв
        reserve = set() if fast else set(self.s.fast_models) - {self.s.model, *self.s.fallback_models}
        key = self._cache_key(chain[0], system, user, schema, effort)
        cached = self._cache_get(key)
        if cached is not None:
            rec.disk_cache, rec.ok, rec.model = True, True, cached.pop("__model", chain[0])
            with self._lock:
                self.stats.disk_cache_hits += 1
            return cached
        suffix, last_err = "", None
        try:
            for attempt in range(3):
                text, model = self._run_chain(chain, system, user + suffix, schema, effort, rec, reserve)
                self._trace(tag, attempt, system, user + suffix, text, rec)
                try:
                    data = parse_json(text)
                except ValueError as e:
                    last_err = e
                    _log(f"    [{tag}] ответ {model} не разобран как JSON ({e}), повтор {attempt + 1}/2")
                    suffix = ("\n\nВНИМАНИЕ: предыдущий ответ не был корректным JSON. Верни только один "
                              "JSON-объект по схеме, без Markdown и текста вокруг.")
                    continue
                rec.ok = True
                with self._lock:
                    self.stats.by_model[model] += 1
                if model not in reserve:  # ответ резервной облегчённой модели не закрепляем в кэше
                    self._cache_put(key, {**data, "__model": model})
                return data
            raise LLMError(f"Модель трижды вернула некорректный JSON: {last_err}")
        finally:
            rec.seconds = time.time() - rec.started
            with self._lock:
                self.stats.seconds += rec.seconds

    def _replay(self, tag: str, rec: CallRecord) -> dict:
        """Ответ из записи прогона (--trace) вместо обращения к модели: офлайн-демо и перестройка отчёта
        новой версией агента на тех же ответах модели."""
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", tag)
        files = sorted(self.replay_dir.glob(f"{safe}-*.json"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
        if not files:
            raise LLMError(f"В записи прогона {self.replay_dir} нет ответа на запрос {tag}: запись сделана "
                           f"другой версией агента или с другими параметрами")
        item = json.loads(files[-1].read_text(encoding="utf-8"))
        try:
            data = parse_json(item.get("response", ""))
        except ValueError as e:
            raise LLMError(f"Ответ {tag} в записи прогона не является JSON: {e}") from e
        rec.model, rec.ok, rec.replayed = item.get("model") or "запись", True, True
        self._usage(rec, inp=item.get("input_tokens", 0), out=item.get("output_tokens", 0),
                    cached=item.get("cached_tokens", 0), thinking=item.get("thinking_tokens", 0))
        with self._lock:
            self.stats.replayed += 1
            self.stats.by_model[rec.model] += 1
        return data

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

    # ------------------------------------------------------------ model chain
    def _order(self, chain: list[str], reserve: set[str] = frozenset()) -> list[str]:
        """Здоровые модели — в порядке цепочки, «остывающие» — после; резерв — всегда в конце."""
        now = time.time()
        alive = [m for m in chain if m not in self._dead]

        def key(m: str):
            until = self._cooldown.get(m, 0)
            return (m in reserve, until > now, until if until > now else 0)
        return sorted(alive, key=key)

    def _mark_fail(self, model: str, delay: float | None) -> None:
        with self._lock:
            self._fails[model] += 1
            cool = delay if delay is not None else min(120.0, 20.0 * self._fails[model])
            self._cooldown[model] = max(self._cooldown.get(model, 0), time.time() + cool)

    def _mark_ok(self, model: str) -> None:
        with self._lock:
            self._fails[model] = 0
            self._cooldown[model] = 0

    def _run_chain(self, chain: list[str], system: str, user: str, schema, effort, rec: CallRecord,
                   reserve: set[str] = frozenset()) -> tuple[str, str]:
        last = "нет доступных моделей"
        for rnd in range(self.s.max_retries + 1):
            order = self._order(chain, reserve)
            if not order:
                break
            # если все модели «остывают» — ждём ближайшую
            wait_for = min(self._cooldown.get(m, 0) for m in order) - time.time()
            if wait_for > 0:
                _log(f"    [{rec.tag}] все модели перегружены, жду {wait_for:.0f} с")
                time.sleep(min(wait_for, 90))
            futures: dict = {}
            idx = 0

            def next_alive() -> bool:
                # модель могла выбыть уже по ходу запроса (квота, общая с другим псевдонимом)
                nonlocal idx
                while idx < len(order) and order[idx] in self._dead:
                    idx += 1
                return idx < len(order)

            def launch() -> None:
                nonlocal idx
                m = order[idx]
                idx += 1
                if idx > 1:
                    with self._lock:
                        self.stats.fallbacks += 1
                futures[self._pool.submit(self._attempt, m, system, user, schema, effort, rec)] = m

            launch()
            while futures:
                # дублируем только на модель того же уровня: медленный, но сильный ответ лучше
                # быстрого ответа облегчённой модели; резерв включается лишь после ошибок
                can_hedge = self.s.hedge_after > 0 and next_alive() and order[idx] not in reserve
                done, _ = wait(futures, timeout=self.s.hedge_after if can_hedge else None,
                               return_when=FIRST_COMPLETED)
                if not done:
                    rec.hedged += 1
                    with self._lock:
                        self.stats.hedges += 1
                    _log(f"    [{rec.tag}] {futures[next(iter(futures))]} молчит {self.s.hedge_after:.0f} с — "
                         f"дублирую запрос на {order[idx]}")
                    launch()
                    continue
                for fut in done:
                    m = futures.pop(fut)
                    try:
                        text = fut.result()
                    except (LLMError, KeyboardInterrupt):
                        raise
                    except Exception as e:  # _Transient и неожиданные ошибки разбора ответа
                        last = f"{m}: {e}"
                        self._mark_fail(m, getattr(e, "delay", None))
                        if not futures and next_alive():
                            _log(f"    [{rec.tag}] {m}: {e} → пробую {order[idx]}")
                            launch()
                        continue
                    self._mark_ok(m)
                    rec.model = m
                    return text, m
            if rnd >= self.s.max_retries:
                break
            with self._lock:
                self.stats.retries += 1
            delay = min(60.0, 4.0 * (2 ** rnd)) + random.uniform(0, 2)
            _log(f"    [{rec.tag}] все модели цепочки не ответили ({last}); повтор через {delay:.0f} с "
                 f"({rnd + 1}/{self.s.max_retries})")
            time.sleep(delay)
        raise LLMError(f"Запрос к LLM не удался: {last}")

    # ----------------------------------------------------------------- attempt
    def _effort(self, model: str, effort: str | None) -> str | None:
        if not effort or model in self._no_thinking:
            return None
        return self._effort_fix.get((model, effort), effort)

    def _attempt(self, model: str, system: str, user: str, schema, effort, rec: CallRecord) -> str:
        """Один HTTP-запрос к конкретной модели (с подстройкой под её возможности)."""
        sch = None if model in self._no_schema else schema
        eff = self._effort(model, effort)
        url, headers, body = getattr(self, f"_build_{self.s.provider}")(model, system, user, sch, eff)
        self._throttle()
        rec.attempts += 1
        with self._lock:
            self.stats.http_requests += 1
        try:
            r = self._session.post(url, headers={"Content-Type": "application/json", **headers}, json=body,
                                   timeout=(15, self.s.timeout))
        except requests.RequestException as e:
            raise _Transient(f"сетевая ошибка {e.__class__.__name__}") from e
        if r.status_code == 200:
            try:
                data = r.json()
            except ValueError as e:
                raise _Transient("ответ сервера не JSON") from e
            return getattr(self, f"_parse_{self.s.provider}")(data, rec)
        if r.status_code in RETRY_STATUS:
            if self._daily_quota(r):
                # псевдонимы делят квоту (gemini-3.5-flash расходует квоту gemini-3.6-flash): сервер называет
                # модель квоты — исключаем и её, чтобы не тратить попытку на другой псевдоним
                owner = re.search(r"model:\s*([\w.\-]+)", r.text)
                self._dead.update({model, owner.group(1)} if owner else {model})
                raise _Transient("исчерпана дневная квота модели"
                                 + (f" (квота {owner.group(1)})" if owner and owner.group(1) != model else ""))
            raise _Transient(f"HTTP {r.status_code}", self._retry_delay(r))
        msg = self._explain(r, model)
        low = msg.lower()
        if r.status_code == 404:
            self._dead.add(model)
            raise _Transient("модель недоступна (HTTP 404)")
        if r.status_code == 400:
            if sch is not None and re.search(r"schema|response_?mime|json_?schema|response_format", low):
                self._no_schema.add(model)
                _log(f"    {model} не принимает JSON Schema — обычный JSON-режим")
                return self._attempt(model, system, user, schema, effort, rec)
            if eff and re.search(r"thinking|reasoning", low):
                if eff == "minimal":
                    self._effort_fix[(model, "minimal")] = "low"
                else:
                    self._no_thinking.add(model)
                return self._attempt(model, system, user, schema, effort, rec)
            if self.s.provider == "openai" and sch is None and self._openai_json_mode and "response_format" in low:
                self._openai_json_mode = False
                return self._attempt(model, system, user, schema, effort, rec)
        raise LLMError(msg)

    # --------------------------------------------------------------- providers
    def _build_gemini(self, model, system, user, schema, effort):
        s = self.s
        gen: dict = {"responseMimeType": "application/json", "maxOutputTokens": s.max_output_tokens}
        if s.temperature is not None:
            gen["temperature"] = s.temperature
        if schema is not None:
            gen["responseJsonSchema"] = schema
        m = re.match(r"gemini-(\d+)", model)
        if effort and m:
            gen["thinkingConfig"] = ({"thinkingLevel": effort} if int(m.group(1)) >= 3
                                     else {"thinkingBudget": _GEMINI_BUDGET[effort]})
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
        return f"{s.base_url}/v1beta/models/{model}:generateContent", {"x-goog-api-key": s.api_key}, body

    def _parse_gemini(self, data: dict, rec: CallRecord) -> str:
        u = data.get("usageMetadata", {})
        self._usage(rec, inp=u.get("promptTokenCount", 0) or 0, out=u.get("candidatesTokenCount", 0) or 0,
                    cached=u.get("cachedContentTokenCount", 0) or 0, thinking=u.get("thoughtsTokenCount", 0) or 0)
        cands = data.get("candidates") or []
        if not cands:
            raise _Transient(f"пустой ответ ({data.get('promptFeedback') or 'нет кандидатов'})")
        cand = cands[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        if cand.get("finishReason") == "MAX_TOKENS":
            raise LLMTruncated("ответ Gemini обрезан по лимиту maxOutputTokens")
        if not text.strip():
            raise _Transient(f"пустой ответ (finishReason={cand.get('finishReason')})")
        return text

    def _build_openai(self, model, system, user, schema, effort):
        s = self.s
        body: dict = {"model": model, "messages": [{"role": "system", "content": system},
                                                   {"role": "user", "content": user}]}
        reasoning = bool(re.match(r"^(o\d|gpt-5)", model))
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "result", "schema": schema, "strict": False}}
        elif self._openai_json_mode:
            body["response_format"] = {"type": "json_object"}
        if s.temperature is not None and not reasoning:
            body["temperature"] = s.temperature
        if effort and reasoning:
            body["reasoning_effort"] = effort
        return f"{s.base_url}/chat/completions", {"Authorization": f"Bearer {s.api_key}"}, body

    def _parse_openai(self, data: dict, rec: CallRecord) -> str:
        u = data.get("usage") or {}
        details = u.get("prompt_tokens_details") or {}
        cdetails = u.get("completion_tokens_details") or {}
        self._usage(rec, inp=u.get("prompt_tokens", 0) or 0, out=u.get("completion_tokens", 0) or 0,
                    cached=details.get("cached_tokens", 0) or 0, thinking=cdetails.get("reasoning_tokens", 0) or 0)
        choice = (data.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            raise LLMTruncated("ответ обрезан по лимиту токенов")
        return (choice.get("message") or {}).get("content") or ""

    def _build_anthropic(self, model, system, user, schema, effort):
        s = self.s
        # системный промпт помечается для кэширования префикса
        body: dict = {"model": model, "max_tokens": min(s.max_output_tokens, 16000),
                      "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                      "messages": [{"role": "user", "content": user}]}
        if s.temperature is not None:
            body["temperature"] = s.temperature
        return f"{s.base_url}/v1/messages", {"x-api-key": s.api_key, "anthropic-version": "2023-06-01"}, body

    def _parse_anthropic(self, data: dict, rec: CallRecord) -> str:
        u = data.get("usage") or {}
        self._usage(rec, inp=(u.get("input_tokens", 0) or 0) + (u.get("cache_read_input_tokens", 0) or 0),
                    out=u.get("output_tokens", 0) or 0, cached=u.get("cache_read_input_tokens", 0) or 0)
        if data.get("stop_reason") == "max_tokens":
            raise LLMTruncated("ответ обрезан по лимиту max_tokens")
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")

    def _build_ollama(self, model, system, user, schema, effort):
        s = self.s
        options: dict = {"num_ctx": s.num_ctx}
        if s.temperature is not None:
            options["temperature"] = s.temperature
        body = {"model": model, "stream": False, "format": schema or "json", "options": options,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        return f"{s.base_url}/api/chat", {}, body

    def _parse_ollama(self, data: dict, rec: CallRecord) -> str:
        self._usage(rec, inp=data.get("prompt_eval_count", 0) or 0, out=data.get("eval_count", 0) or 0)
        if data.get("done_reason") == "length":
            raise LLMTruncated("ответ обрезан по лимиту контекста")
        return (data.get("message") or {}).get("content") or ""

    # -------------------------------------------------------------------- http
    def _usage(self, rec: CallRecord, inp: int = 0, out: int = 0, cached: int = 0, thinking: int = 0) -> None:
        with self._lock:
            rec.input_tokens += inp
            rec.output_tokens += out
            rec.cached_tokens += cached
            rec.thinking_tokens += thinking
            self.stats.input_tokens += inp
            self.stats.output_tokens += out
            self.stats.cached_tokens += cached
            self.stats.thinking_tokens += thinking

    @property
    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = self._local.session = requests.Session()
        return sess

    def _throttle(self) -> None:
        """Минимальный интервал между запросами — общий для всех потоков."""
        if self.s.min_interval <= 0:
            return
        with self._lock:
            now = time.time()
            start = max(now, self._next_slot)
            self._next_slot = start + self.s.min_interval
        if start > now:
            time.sleep(start - now)

    def _get(self, url: str, headers: dict) -> dict:
        try:
            r = self._session.get(url, headers=headers, timeout=60)
        except requests.RequestException as e:
            raise LLMError(f"Сетевая ошибка: {e}") from e
        if r.status_code != 200:
            raise LLMError(self._explain(r, self.s.model))
        return r.json()

    @staticmethod
    def _retry_delay(r: requests.Response) -> float | None:
        ra = r.headers.get("Retry-After")
        if ra:
            try:
                return min(120.0, float(ra)) + 1
            except ValueError:
                pass
        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', r.text)
        return min(120.0, float(m.group(1))) + 2 if m else None

    @staticmethod
    def _daily_quota(r: requests.Response) -> bool:
        return r.status_code == 429 and bool(re.search(r"PerDay|per day|daily", r.text, re.I)) \
            and not re.search(r"PerMinute|per minute", r.text, re.I)

    def _explain(self, r: requests.Response, model: str) -> str:
        try:
            payload = r.json()
            err = payload.get("error") if isinstance(payload, dict) else None
            msg = err.get("message") if isinstance(err, dict) else (err or payload.get("message"))
        except (ValueError, AttributeError):
            msg = None
        msg = str(msg or r.text[:500]).strip().rstrip(".")
        hint = ""
        if r.status_code in (401, 403) or "api key" in msg.lower():
            hint = " Проверьте API-ключ в .env."
        elif r.status_code == 404:
            hint = f" Модель `{model}` недоступна. Список доступных: python -m req_review --list-models"
        return f"HTTP {r.status_code} от {self.s.title} ({model}): {msg}.{hint}"

    # ------------------------------------------------------------ cache/trace
    def _cache_key(self, model: str, system: str, user: str, schema: dict | None, effort: str | None) -> str:
        raw = json.dumps([self.s.provider, model, self.s.temperature, effort, system, user, schema],
                         ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> dict | None:
        if not self.cache_dir:
            return None
        p = self.cache_dir / f"{key}.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
        return None

    def _cache_put(self, key: str, data: dict) -> None:
        if self.cache_dir:
            (self.cache_dir / f"{key}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _trace(self, tag: str, attempt: int, system: str, user: str, response: str, rec: CallRecord) -> None:
        if not self.trace_dir:
            return
        name = f"{re.sub(r'[^A-Za-z0-9_-]+', '_', tag)}-{attempt}.json"
        (self.trace_dir / name).write_text(json.dumps(
            {"provider": self.s.provider, "model": rec.model, "tag": tag,
             "seconds": round(time.time() - rec.started, 2), "attempts": rec.attempts, "hedged": rec.hedged,
             "input_tokens": rec.input_tokens, "cached_tokens": rec.cached_tokens,
             "output_tokens": rec.output_tokens, "thinking_tokens": rec.thinking_tokens,
             "system": system, "user": user, "response": response}, ensure_ascii=False, indent=1), encoding="utf-8")
