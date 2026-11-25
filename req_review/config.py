"""Настройки подключения к LLM из переменных окружения и файла .env."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROVIDERS = {
    "gemini": {"key": "GEMINI_API_KEY", "model": "GEMINI_MODEL", "default_model": "gemini-3.8-flash",
               "base": "GEMINI_BASE_URL", "default_base": "https://generativelanguage.googleapis.com",
               "title": "Google Gemini API"},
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

    @property
    def title(self) -> str:
        return PROVIDERS[self.provider]["title"]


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

    raw_t = os.environ.get("LLM_TEMPERATURE", "").strip().lower()
    if raw_t in ("default", "none", "auto"):
        temperature = None
    elif raw_t:
        temperature = _float("LLM_TEMPERATURE", 0.0)
    else:
        # Для Gemini 3.x Google рекомендует оставлять температуру модели по умолчанию.
        m = re.match(r"gemini-(\d+)", model)
        temperature = None if (provider == "gemini" and m and int(m.group(1)) >= 3) else 0.0

    return Settings(
        provider=provider, model=model, api_key=api_key, base_url=base, temperature=temperature,
        max_retries=int(_float("LLM_MAX_RETRIES", 6)), min_interval=_float("LLM_MIN_INTERVAL", 0.0),
        timeout=_float("LLM_TIMEOUT", 300.0), max_output_tokens=int(_float("LLM_MAX_OUTPUT_TOKENS", 32768)),
        num_ctx=int(_float("OLLAMA_NUM_CTX", 32768)), env_file=used_env,
    )
