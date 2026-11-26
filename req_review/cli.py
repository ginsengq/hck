"""Командная строка: python -m req_review <файл требований> <файл отчёта>."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import AGENT_NAME, __version__
from .config import PROJECT_ROOT, PROVIDERS, ConfigError, load_settings
from .llm import LLMClient, LLMError
from .loader import SUPPORTED, DocumentError, load_document
from .pipeline import DEFAULT_EFFORT, FAST_EFFORT, Reviewer
from .report import RunMeta, render_markdown, to_json
from .scoring import compare


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def agent_version() -> str:
    base = f"{AGENT_NAME} {__version__}"
    commit = _git("rev-parse", "--short", "HEAD")
    if not commit:
        return f"{base} (вне git-репозитория: коммит не определён)"
    tag = _git("describe", "--tags", "--exact-match", "HEAD")
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", "req_review", "review.py", "requirements.txt")
    s = f"{base} · коммит `{commit}`" + (f" · тег `{tag}`" if tag else "")
    if dirty:
        s += " · есть незакоммиченные изменения кода агента"
    return s


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(
        prog="python -m req_review",
        description="Агент статической проверки требований (ISO/IEC/IEEE 29148:2018, IEEE Std 830-1998). "
                    f"Входные форматы: {', '.join(SUPPORTED)}. Отчёт — Markdown на русском + JSON рядом.")
    ap.add_argument("input", nargs="?", help="путь к файлу требований, например docs/requirements.md")
    ap.add_argument("output", nargs="?", help="путь к файлу отчёта, например reports/report.md")
    ap.add_argument("--provider", choices=list(PROVIDERS), help="провайдер LLM (по умолчанию из .env)")
    ap.add_argument("--model", help="модель (по умолчанию из .env)")
    ap.add_argument("--env-file", help="путь к файлу с ключами (по умолчанию .env)")
    ap.add_argument("--batch-size", type=int, default=7, help="требований в одном запросе проверки (7)")
    ap.add_argument("--concurrency", type=int, help="параллельных запросов к LLM (по умолчанию 4 или LLM_CONCURRENCY)")
    ap.add_argument("--fast", action="store_true", help="быстрый режим: минимальные «размышления» модели на всех этапах")
    ap.add_argument("--single-model", action="store_true",
                    help="все этапы на одной модели, без резервных и быстрых моделей (строгая воспроизводимость)")
    ap.add_argument("--no-verify", action="store_true", help="не выполнять самопроверку замечаний")
    ap.add_argument("--json", dest="json_path", help="куда записать JSON (по умолчанию рядом с отчётом)")
    ap.add_argument("--no-json", action="store_true", help="не записывать JSON")
    ap.add_argument("--trace", help="папка для сохранения всех запросов и ответов LLM")
    ap.add_argument("--cache", help="папка дискового кэша ответов LLM (повторный прогон без обращений к модели)")
    ap.add_argument("--baseline", help="JSON предыдущего прогона: в отчёт добавится динамика "
                                       "(устранено / осталось / новые)")
    ap.add_argument("--list-models", action="store_true", help="показать модели, доступные по ключу, и выйти")
    ap.add_argument("--version", action="version", version=f"{AGENT_NAME} {__version__}")
    args = ap.parse_args(argv)

    try:
        settings = load_settings(args.provider, args.model, args.env_file)
        if args.list_models:
            models = LLMClient(settings).list_models()
            print(f"Модели {settings.title} (текущая: {settings.model}):")
            for m in models:
                print("  " + m)
            return 0
        if not args.input or not args.output:
            ap.error("укажите путь к файлу требований и путь к файлу отчёта")

        started = datetime.now().astimezone()
        in_path, out_path = Path(args.input), Path(args.output)
        if out_path.is_dir():
            out_path = out_path / "report.md"
        baseline = None
        if args.baseline:  # читаем до прогона: файл может совпадать с новым JSON и будет перезаписан
            try:
                baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise ConfigError(f"Не удалось прочитать базовый прогон {args.baseline}: {e}") from e
        print(f"Документ: {in_path}", file=sys.stderr)
        doc = load_document(in_path)
        print(f"  «{doc.title}», {doc.fmt}, строк: {doc.line_count}", file=sys.stderr)
        if args.single_model:
            settings.fallback_models, settings.fast_models, settings.hedge_after = [], [], 0.0
        if args.concurrency:
            settings.concurrency = max(1, args.concurrency)
        llm = LLMClient(settings, trace_dir=args.trace, cache_dir=args.cache)
        print(f"Модель: {settings.title} / {settings.model}; {llm.routing()}; "
              f"параллельно: {settings.concurrency}", file=sys.stderr)

        effort = FAST_EFFORT if args.fast else None
        result = Reviewer(llm, batch_size=args.batch_size, verify=not args.no_verify,
                          concurrency=settings.concurrency, effort=effort).run(doc)

        meta = RunMeta(
            started=started, finished=datetime.now().astimezone(), model=llm.describe(),
            agent_version=agent_version(),
            command="python -m req_review " + " ".join(argv if argv is not None else sys.argv[1:]),
            input_display=_display(in_path), stats=llm.stats, batch_size=args.batch_size,
            verify=not args.no_verify, routing=llm.routing(), concurrency=settings.concurrency,
            effort={**DEFAULT_EFFORT, **(effort or {})}, fast_models=list(settings.fast_models),
            baseline=compare(result, doc.sha256, baseline, _display(Path(args.baseline))) if baseline else None)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_markdown(doc, result, meta), encoding="utf-8")
        print(f"\nОтчёт: {out_path}", file=sys.stderr)
        if not args.no_json:
            jpath = Path(args.json_path) if args.json_path else out_path.with_suffix(".json")
            jpath.parent.mkdir(parents=True, exist_ok=True)
            jpath.write_text(to_json(doc, result, meta), encoding="utf-8")
            print(f"JSON:  {jpath}", file=sys.stderr)
        uniq = [f for f in result.findings if f.unique]
        crit = sum(f.severity == "critical" for f in uniq)
        print(f"Требований: {len(result.requirements)}; уникальных нарушений: {len(uniq)} (критичных: {crit}); "
              f"разработка: {result.synthesis.dev}; тестирование: {result.synthesis.test}", file=sys.stderr)
        if result.warnings:
            print(f"Предупреждений: {len(result.warnings)} (см. приложение Д отчёта)", file=sys.stderr)
        return 0
    except (ConfigError, DocumentError, LLMError) as e:
        print(f"\nОшибка: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nПрервано пользователем", file=sys.stderr)
        return 130
