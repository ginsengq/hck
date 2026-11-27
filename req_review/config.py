"""Настройки подключения к LLM из переменных окружения и файла .env."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROVIDERS = {
    "gemini": {"key": "GEMINI_API_KEY", "model": "GEMINI_MODEL", "default_model": "gemini-3.8-flash",
               "base": "GEMINI_BASE_URL", "default_base": "https://generativelanguage.googleapis.com",
               "title": "Google Gemini API",
               # бесплатные модели часто перегружены (503) — держим резерв и быстрые модели для простых этапов
               # gemma-4-31b-it — открытая модель с отдельной (обычно большей) квотой бесплатного тарифа
               "default_fallback": ["gemini-3.6-flash", "gemini-3-flash-preview", "gemma-4-31b-it"],
               "default_fast": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]},
    "openai": {"key": "OPENAI_API_KEY", "model": "OPENAI_MODEL", "default_model": "gpt-4o-mini",
               "base": "OPENAI_BASE_URL", "default_base": "https://api.openai.com/v1",
               "title": "OpenAI-совместимый API"},
    "anthropic": {"key": "ANTHROPIC_API_KEY", "model": "ANTHROPIC_MODEL", "default_model": "claude-sonnet-5-5",
                  "base": None, "default_base": "https://api.anthropic.com", "title": "Anthropic API"},
    "ollama": {"key": None, "model": "OLLAMA_MODEL", "default_model": "qwen2.5:14b",
               "base": "OLLAMA_BASE_URL", "default_base": "http://localhost:11434", "title": "Ollama (локально)"},
}

_PLACEHOLDER = re.compile(r"^(your_.*|<.*>|changeme|xxx+|)$", re.I)


class ConfigError(RuntimeError):
    pass


@dataclass
class Settings:
    provider: str
    model: str
    api_key: str | None
    base_url: str
    temperature: float | None
    max_retries: int
    min_interval: float
    timeout: float
    max_output_tokens: int
    num_ctx: int
    env_file: str | None
    fallback_models: list[str] = field(default_factory=list)  # резерв при перегрузке основной модели
    fast_models: list[str] = field(default_factory=list)      # для механических этапов (нарезка, итог)
    hedge_after: float = 0.0     # через сколько секунд дублировать зависший запрос на резервную модель
    concurrency: int = 4
    max_calls: int = 0  # предел обращений к модели за прогон (0 — без предела)

    @property
    def title(self) -> str:
        return PROVIDERS[self.provider]["title"]

    def chain(self, fast: bool = False) -> list[str]:
        """Порядок моделей для запроса.

        Механические этапы: быстрые → основная → резервные.
        Аналитические этапы: основная → резервные → быстрые (последний резерв: лучше ответ
        облегчённой модели, чем провал этапа, когда квоты сильных моделей исчерпаны).
        """
        strong = [self.model] + self.fallback_models
        models = self.fast_models + strong if fast else strong + self.fast_models
        return list(dict.fromkeys(m for m in models if m))


def load_env(env_file: str | None = None) -> str | None:
    """Загружает .env (не перезаписывая уже заданные переменные). Возвращает путь к файлу."""
    candidates = [Path(env_file)] if env_file else [Path.cwd() / ".env", PROJECT_ROOT / ".env"]
    for c in candidates:
        if c.is_file():
            try:
                from dotenv import load_dotenv
                load_dotenv(c, override=False)
            except ImportError:  # простой разбор, если python-dotenv не установлен
                for raw in c.read_text(encoding="utf-8-sig").splitlines():
                    raw = raw.strip()
                    if raw and not raw.startswith("#") and "=" in raw:
                        k, v = raw.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            return str(c)
    if env_file:
        raise ConfigError(f"Файл настроек не найден: {env_file}")
    return None


def _env(name: str | None) -> str | None:
    if not name:
        return None
    v = os.environ.get(name, "").strip()
    return None if _PLACEHOLDER.match(v) else v


def _float(name: str, default: float) -> float:
    v = os.environ.get(name, "").strip()
    try:
        return float(v) if v else default
    except ValueError as e:
        raise ConfigError(f"{name} должно быть числом, получено: {v!r}") from e


def load_settings(provider: str | None = None, model: str | None = None,
                  env_file: str | None = None) -> Settings:
    used_env = load_env(env_file)
    provider = (provider or os.environ.get("LLM_PROVIDER", "")).strip().lower() or None
    if provider is None:
        for name in ("gemini", "openai", "anthropic"):
            if _env(PROVIDERS[name]["key"]):
                provider = name
                break
        else:
            if _env("OLLAMA_BASE_URL") or _env("OLLAMA_MODEL"):
                provider = "ollama"
    if provider is None:
        raise ConfigError(
            "Не найден ключ LLM. Скопируйте .env.example в .env и укажите GEMINI_API_KEY "
            "(бесплатный ключ: https://aistudio.google.com/apikey) или ключ другого провайдера.")
    if provider not in PROVIDERS:
        raise ConfigError(f"Неизвестный провайдер {provider!r}. Доступны: {', '.join(PROVIDERS)}")
    p = PROVIDERS[provider]
    api_key = _env(p["key"])
    if p["key"] and not api_key:
        raise ConfigError(f"Для провайдера {provider} не задан {p['key']} (в .env или переменных окружения).")
    model = model or _env(p["model"]) or p["default_model"]
    base = (_env(p["base"]) or p["default_base"]).rstrip("/")
    url = urlparse(base)
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ConfigError(f"Некорректный адрес API: {base!r}")
    if api_key and url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ConfigError(f"Адрес API {base} без HTTPS: ключ ушёл бы по сети открытым текстом. "
                          f"Укажите https:// или локальный адрес.")

    raw_t = os.environ.get("LLM_TEMPERATURE", "").strip().lower()
    if raw_t in ("default", "none", "auto"):
        temperature = None
    elif raw_t:
        temperature = _float("LLM_TEMPERATURE", 0.0)
    else:
        # Для Gemini 3.x Google рекомендует оставлять температуру модели по умолчанию.
        m = re.match(r"gemini-(\d+)", model)
        temperature = None if (provider == "gemini" and m and int(m.group(1)) >= 3) else 0.0

    def _models(name: str, default: list[str]) -> list[str]:
        raw = os.environ.get(name)
        if raw is None:
            return list(default)
        return [m.strip() for m in raw.split(",") if m.strip()]

    def _num(name: str, default: float, lo: float, hi: float) -> float:
        v = _float(name, default)
        if not lo <= v <= hi:
            raise ConfigError(f"{name} должно быть в диапазоне {lo:g}…{hi:g}, получено: {v:g}")
        return v

    return Settings(
        provider=provider, model=model, api_key=api_key, base_url=base, temperature=temperature,
        max_retries=int(_num("LLM_MAX_RETRIES", 4, 0, 20)), min_interval=_num("LLM_MIN_INTERVAL", 0.0, 0, 120),
        timeout=_num("LLM_TIMEOUT", 180.0, 5, 3600),
        max_output_tokens=int(_num("LLM_MAX_OUTPUT_TOKENS", 32768, 1024, 1_000_000)),
        num_ctx=int(_num("OLLAMA_NUM_CTX", 32768, 2048, 2_000_000)), env_file=used_env,
        fallback_models=_models("LLM_FALLBACK_MODELS", p.get("default_fallback", [])),
        fast_models=_models("LLM_FAST_MODELS", p.get("default_fast", [])),
        hedge_after=_num("LLM_HEDGE_AFTER", 90.0, 0, 3600), concurrency=int(_num("LLM_CONCURRENCY", 4, 1, 32)),
    )
