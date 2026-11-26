"""Конвейер проверки требований.

Граф этапов (стрелка — зависимость, «∥» — выполняется параллельно):

    эвристики (локально)
    ├── нарезка: части документа ∥                    ─┐
    │       └── проверка требований: пакеты ∥          ├── самопроверка: кластеры ∥ ── итог
    └── проверка набора (стартует сразу, ∥ нарезке)  ─┘

Все запросы начинаются с одинакового префикса «системный промпт + документ», поэтому
провайдеры с кэшированием префикса обрабатывают документ один раз.
"""
from __future__ import annotations

import math
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from . import heuristics, prompts, schemas
from .criteria import (BY_CODE, INDIVIDUAL_CODES, SET_CODES, TEST_BLOCKING, apply_severity_policy,
                       normalize_criterion, normalize_severity)
from .heuristics import Signal
from .llm import LLMClient, LLMError, LLMTruncated
from .loader import Document, Location, clean_inline, normalize

KINDS_RU = {
    "business": "Бизнес-цель", "functional": "Функциональное", "nonfunctional": "Нефункциональное",
    "ui": "UI", "process": "Процесс", "architecture": "Архитектура", "data": "Данные",
    "integration": "Интеграция", "api": "API", "acceptance": "Критерий приёмки", "constraint": "Ограничение",
}
MAX_FULL_CONTEXT = 300_000   # символов: больше — передаём окно вокруг фрагмента
EXTRACT_LINES_PER_PART = 45  # содержательных строк на одну параллельную часть нарезки
VERIFY_PER_CALL = 30         # замечаний в одном запросе самопроверки

# уровень «размышлений» модели по этапам: None — значение модели по умолчанию
DEFAULT_EFFORT = {"extract": "low", "set": None, "check": None, "verify": "low", "synthesis": "low"}
FAST_EFFORT = {"extract": "minimal", "set": "low", "check": "low", "verify": "minimal", "synthesis": "minimal"}

FAST_STAGES = {"extract", "synthesis"}  # механические этапы — на быстрые модели цепочки
STAGE_RU = {"heuristics": "Эвристики", "extract": "Нарезка", "set": "Проверка набора",
            "check": "Проверка требований", "verify": "Самопроверка", "synthesis": "Итог"}


@dataclass
class Requirement:
    id: str
    doc_id: str | None
    section: str
    start: int
    end: int
    quote: str
    summary: str
    kind: str
    match: str


@dataclass
class Evidence:
    quote: str
    start: int
    end: int
    match: str  # exact | fuzzy | lines | requirement | none


@dataclass
class Finding:
    id: str
    scope: str  # requirement | set
    requirements: list[str]
    criterion: str
    severity: str
    title: str
    description: str
    evidence: list[Evidence]
    recommendation: str
    status: str = "unverified"  # confirmed | rejected | unverified
    original_severity: str | None = None
    verify_note: str = ""
    duplicate_of: str | None = None
    severity_changed_by: list[str] = field(default_factory=list)  # самопроверка, политика

    @property
    def counted(self) -> bool:
        return self.status != "rejected"

    @property
    def unique(self) -> bool:
        return self.counted and not self.duplicate_of


@dataclass
class ReqResult:
    req_id: str
    checked: bool
    na: list[str] = field(default_factory=list)
    rewrite: str | None = None
    findings: list[str] = field(default_factory=list)


@dataclass
class SetVerdict:
    criterion: str
    status: str  # ok | issue | unknown
    comment: str


@dataclass
class Synthesis:
    dev: str
    test: str
    summary: str
    dev_rationale: str
    test_rationale: str
    top_fixes: list[dict]
    generated_by: str  # llm | rule


@dataclass
class StageTiming:
    stage: str
    start: float  # секунды от начала прогона
    end: float


@dataclass
class ReviewResult:
    requirements: list[Requirement]
    req_results: dict[str, ReqResult]
    findings: list[Finding]
    set_verdicts: list[SetVerdict]
    synthesis: Synthesis
    signals: list[Signal]
    uncovered: list[int]
    warnings: list[str]
    verified: bool
    timings: list[StageTiming] = field(default_factory=list)
    started_at: float = 0.0


# --------------------------------------------------------------------------- #
def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _lines(v) -> tuple[int, int] | None:
    nums: list[int] = []
    if isinstance(v, (int, float)):
        nums = [int(v)]
    elif isinstance(v, str):
        nums = [int(x) for x in re.findall(r"\d+", v)]
    elif isinstance(v, (list, tuple)):
        for x in v:
            try:
                nums.append(int(x))
            except (TypeError, ValueError):
                nums += [int(y) for y in re.findall(r"\d+", str(x))]
    if not nums:
        return None
    a, b = nums[0], nums[-1] if len(nums) > 1 else nums[0]
    return (a, b) if b >= a else (a, a)


def _overlap(quote: str, text: str) -> float:
    """Доля слов цитаты (от 3 букв), которые встречаются в тексте."""
    wq = set(re.findall(r"\w{3,}", normalize(quote)))
    wt = set(re.findall(r"\w{3,}", normalize(text)))
    return len(wq & wt) / len(wq) if wq else 0.0


def _clean_id(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip().strip("*`").strip().rstrip(".:").strip()
    return None if s.lower() in ("", "null", "none", "—", "-", "нет", "n/a") else s


def _str(v, limit: int = 2000) -> str:
    return re.sub(r"\s+", " ", str(v or "")).strip()[:limit]


def _ids(v) -> list[int]:
    if not v:
        return []
    if isinstance(v, str):
        v = re.split(r"[,;\s]+", v)
    out = []
    for x in v:
        m = re.search(r"R-?(\d+)", str(x), re.I)
        if m:
            out.append(int(m.group(1)))
    return out


def _did(v) -> str | None:
    m = re.search(r"D-?(\d+)", str(v or ""), re.I)
    return f"D-{int(m.group(1)):03d}" if m else None


class Reviewer:
    def __init__(self, llm: LLMClient, batch_size: int = 7, verify: bool = True, concurrency: int = 4,
                 effort: dict | None = None, log=_log):
        self.llm = llm
        self.batch_size = max(1, batch_size)
        self.verify = verify
        self.concurrency = max(1, concurrency)
        self.effort = {**DEFAULT_EFFORT, **(effort or {})}
        self.log = log
        self.warnings: list[str] = []
        self.timings: list[StageTiming] = []
        self._rid: dict[int, str] = {}
        self._t0 = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ util
    def _warn(self, msg: str) -> None:
        with self._lock:
            self.warnings.append(msg)

    def _timed(self, stage: str, fn, *args):
        start = time.time() - self._t0
        try:
            return fn(*args)
        finally:
            with self._lock:
                self.timings.append(StageTiming(stage, start, time.time() - self._t0))

    def _ask(self, prompt: str, tag: str, stage: str, schema: dict) -> dict:
        return self.llm.complete_json(prompts.SYSTEM, prompt, tag=tag, schema=schema,
                                      effort=self.effort.get(stage), fast=stage in FAST_STAGES)

    def _doc_block(self, doc: Document, start: int = 1, end: int | None = None) -> str:
        """Весь документ (общий префикс для кэша) или окно вокруг фрагмента для очень больших документов."""
        if sum(len(ln.text) for ln in doc.lines) <= MAX_FULL_CONTEXT:
            return prompts.document_block(doc.title, doc.numbered())
        a, b = max(1, start - 150), min(doc.line_count, (end or start) + 150)
        return prompts.document_block(doc.title, doc.numbered(a, b), a, b)

    def _catalog(self, doc: Document, reqs: list[Requirement]) -> str:
        return "\n".join(f"{r.id} | {r.doc_id or '—'} | {doc.ref(r.start, r.end, section=False)} | {r.summary}"
                         for r in reqs)

    def _rid_of(self, n: int) -> str | None:
        return self._rid.get(n)

    # ------------------------------------------------------------------- run
    def run(self, doc: Document) -> ReviewResult:
        self._t0 = time.time()
        signals = self._timed("heuristics", heuristics.scan, doc)
        self.log(f"[1/5] Эвристики: сигналов {len(signals)}")
        pool = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="llm")
        try:
            # проверка набора не зависит от нарезки — стартует сразу и идёт параллельно
            set_future = pool.submit(self._timed, "set", self.check_set, doc, signals)
            self.log("[2/5] Нарезка требований ∥ проверка набора…")
            reqs = self._timed("extract", self.extract, doc, pool)
            self.log(f"      выделено требований: {len(reqs)}")

            self.log(f"[3/5] Проверка требований: {math.ceil(len(reqs) / self.batch_size)} пакетов, "
                     f"до {self.concurrency} параллельно…")
            results, req_findings = self._timed("check", self.check_requirements, doc, reqs, signals, pool)
            set_verdicts, set_findings = self._set_result(set_future, doc, reqs)

            order = {r.id: i for i, r in enumerate(reqs)}
            req_findings.sort(key=lambda t: (order.get(t[1].requirements[0], 10 ** 6), t[0]))
            findings = [f for _, f in req_findings] + set_findings
            for i, f in enumerate(findings, 1):
                f.id = f"D-{i:03d}"
            for f in findings:
                if f.scope == "requirement":
                    results[f.requirements[0]].findings.append(f.id)
            self._premerge_duplicates(findings)

            if self.verify and findings:
                self.log(f"[4/5] Самопроверка {len(findings)} замечаний…")
                self._timed("verify", self.verify_findings, doc, reqs, findings, pool)
            else:
                self.log("[4/5] Самопроверка пропущена")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        for f in findings:
            sev = apply_severity_policy(f.criterion, f.severity)
            if sev != f.severity:
                f.original_severity = f.original_severity or f.severity
                f.severity = sev
                f.severity_changed_by.append("политика серьёзности")
        for v in set_verdicts:
            if any(f.counted and f.scope == "set" and f.criterion == v.criterion
                   and f.severity in ("critical", "major") for f in set_findings):
                v.status = "issue"
        for rr in results.values():
            if not any(f.counted for f in findings if f.id in rr.findings):
                rr.rewrite = None

        self.log("[5/5] Итог и приоритеты…")
        synthesis = self._timed("synthesis", self.synthesize, doc, reqs, findings, set_verdicts)
        return ReviewResult(reqs, results, findings, set_verdicts, synthesis, signals,
                            self._uncovered(doc, reqs), self.warnings, self.verify and bool(findings),
                            sorted(self.timings, key=lambda t: t.start), self._t0)

    # --------------------------------------------------------------- extract
    @staticmethod
    def _extract_ranges(doc: Document) -> list[tuple[int, int]]:
        """Делит документ на части по заголовкам (~EXTRACT_LINES_PER_PART содержательных строк)."""
        content = sum(1 for ln in doc.lines if ln.text.strip())
        parts = min(8, max(1, round(content / EXTRACT_LINES_PER_PART)))
        if parts == 1:
            return [(1, doc.line_count)]
        target = content / parts
        ranges, start, count = [], 1, 0
        for ln in doc.lines:
            if ln.is_heading and ln.no > start and count >= 0.6 * target and len(ranges) < parts - 1:
                ranges.append((start, ln.no - 1))
                start, count = ln.no, 0
            if ln.text.strip():
                count += 1
        ranges.append((start, doc.line_count))
        return ranges

    def extract(self, doc: Document, pool: ThreadPoolExecutor) -> list[Requirement]:
        ranges = self._extract_ranges(doc)
        futures = []
        for a, b in ranges:
            whole = (a, b) == (1, doc.line_count)
            prompt = prompts.extract_prompt(self._doc_block(doc, a, b))
            if not whole:
                prompt += (f"\n\nВАЖНО: выделяй требования только из строк {a}–{b}. Остальной документ — "
                           f"контекст, его требования выделяются отдельно.")
            futures.append(pool.submit(self._ask, prompt, f"extract_{a}", "extract", schemas.EXTRACT))
        raw: list[dict] = []
        for (a, b), fut in zip(ranges, futures):
            items = fut.result().get("requirements") or []
            for it in items:
                if isinstance(it, dict):
                    it["_range"] = (a, b)
                    raw.append(it)
        if len(ranges) > 1:
            self.log(f"      частей: {len(ranges)} ({', '.join(f'{a}–{b}' for a, b in ranges)})")

        found: list[tuple[int, int, Requirement]] = []
        seen: set[tuple] = set()
        for order, it in enumerate(raw):
            quote = _str(it.get("quote"), 600)
            lines = _lines(it.get("lines"))
            loc = doc.locate(quote, lines[0] if lines else None) if quote else Location(0, 0, "none")
            if loc.match == "none" and lines and doc.valid(lines[0]):
                end = max(lines[0], min(lines[1], doc.line_count))
                # пересказ вместо цитаты принимаем, только если он заметно совпадает с этими строками
                if _overlap(quote, doc.text(lines[0], end)) >= 0.5:
                    loc = Location(lines[0], end, "lines")
            if loc.match == "none":
                self._warn(f"Нарезка: требование «{quote[:80]}» не найдено в документе и пропущено")
                continue
            if loc.match == "exact" and lines and lines[1] > loc.end and lines[0] <= loc.end \
                    and doc.valid(lines[1]) and lines[1] - loc.start < 12:
                loc = Location(loc.start, lines[1], "exact")  # цитата — начало многострочного требования
            a, b = it["_range"]
            if not (a - 1 <= loc.start <= b + 1):
                continue  # требование из чужой части — его выделит своя часть
            kind = _str(it.get("kind"), 40).lower()
            key = (loc.start, loc.end, normalize(quote)[:60])
            if key in seen:
                continue
            seen.add(key)
            found.append((loc.start, order, Requirement(
                id="", doc_id=_clean_id(it.get("doc_id")),
                section=doc.line(loc.start).section or _str(it.get("section"), 200),
                start=loc.start, end=loc.end, quote=clean_inline(quote), summary=_str(it.get("summary"), 300),
                kind=kind if kind in KINDS_RU else "functional", match=loc.match)))
        found.sort(key=lambda t: (t[0], t[1]))
        reqs = [t[2] for t in found]
        if not reqs:
            raise LLMError("Модель не выделила ни одного требования — проверьте документ и модель")

        # полный текст требования берём из документа, если строки не делит несколько требований
        owners: dict[int, int] = {}
        for r in reqs:
            for no in range(r.start, r.end + 1):
                owners[no] = owners.get(no, 0) + 1
        for r in reqs:
            if r.match != "fuzzy" and all(owners[no] == 1 for no in range(r.start, r.end + 1)):
                full = clean_inline(" ".join(doc.line(i).text for i in range(r.start, r.end + 1)))
                if len(full) >= len(r.quote):
                    r.quote = full[:800]
            elif r.match == "fuzzy":
                r.quote = clean_inline(" ".join(doc.line(i).text for i in range(r.start, r.end + 1)))[:800]
        width = 2 if len(reqs) < 100 else 3
        self._rid = {}
        for i, r in enumerate(reqs, 1):
            r.id = f"R-{i:0{width}d}"
            self._rid[i] = r.id
        return reqs

    # -------------------------------------------------------------- evidence
    def _evidence(self, doc: Document, raw, fallback: Requirement | None) -> list[Evidence]:
        out: list[Evidence] = []
        for e in raw if isinstance(raw, list) else ([raw] if raw else []):
            if isinstance(e, str):
                q, lines = e, None
            elif isinstance(e, dict):
                q, lines = str(e.get("quote") or ""), _lines(e.get("lines"))
            else:
                continue
            q = clean_inline(q)[:400]
            if len(q) < 2:
                continue
            loc = doc.locate(q, lines[0] if lines else None)
            if loc.match == "none":
                a, b = lines if lines and doc.valid(lines[0]) else (0, 0)
                out.append(Evidence(q, a, b, "none"))
            else:
                out.append(Evidence(q, loc.start, loc.end, loc.match))
        if fallback and not any(e.match != "none" for e in out):
            out.append(Evidence(fallback.quote[:400], fallback.start, fallback.end, "requirement"))
        return out

    def _finding(self, doc: Document, iss: dict, scope: str, allowed: list[str], reqs_ids: list[str],
                 fallback: Requirement | None) -> Finding:
        crit = normalize_criterion(iss.get("criterion"), allowed)
        if crit is None:
            crit = "CMP" if scope == "requirement" else "S-CMP"
            self._warn(f"Неизвестный критерий «{iss.get('criterion')}» заменён на {crit}")
        return Finding(
            id="", scope=scope, requirements=reqs_ids, criterion=crit,
            severity=normalize_severity(iss.get("severity")), title=_str(iss.get("title"), 200),
            description=_str(iss.get("description"), 1500),
            evidence=self._evidence(doc, iss.get("evidence"), fallback),
            recommendation=_str(iss.get("recommendation"), 1000))

    # ---------------------------------------------------------- requirements
    def _check_batch(self, doc: Document, batch: list[Requirement], signals: list[Signal], catalog: str) -> dict:
        batch_txt = "\n\n".join(
            f"[{r.id}] ID в документе: {r.doc_id or 'нет'}; {doc.ref(r.start, r.end)}; тип: {r.kind}\n"
            f"Текст: «{r.quote}»\n"
            f"Подсказки эвристик: {heuristics.describe(heuristics.for_lines(signals, r.start, r.end))}"
            for r in batch)
        ids = [r.id for r in batch]
        prompt = prompts.check_prompt(self._doc_block(doc, batch[0].start, batch[-1].end), catalog, batch_txt, ids)
        return self._ask(prompt, f"check_{ids[0]}", "check", schemas.CHECK)

    def check_requirements(self, doc: Document, reqs: list[Requirement], signals: list[Signal],
                           pool: ThreadPoolExecutor):
        catalog = self._catalog(doc, reqs)
        results: dict[str, ReqResult] = {}
        findings: list[tuple[int, Finding]] = []
        retried: set[str] = set()
        pending: dict[Future, list[Requirement]] = {}
        last_error = "модель не вернула результаты"

        def submit(batch: list[Requirement]) -> None:
            pending[pool.submit(self._check_batch, doc, batch, signals, catalog)] = batch

        for i in range(0, len(reqs), self.batch_size):
            submit(reqs[i:i + self.batch_size])
        n_done = 0
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                batch = pending.pop(fut)
                ids = [r.id for r in batch]
                try:
                    data = fut.result()
                except LLMTruncated:
                    if len(batch) > 1:
                        mid = len(batch) // 2
                        submit(batch[:mid])
                        submit(batch[mid:])
                        self.log(f"      ответ обрезан — делю пакет {ids[0]}…{ids[-1]}")
                    else:
                        self._unchecked(results, batch, "ответ модели обрезан по лимиту токенов")
                    continue
                except LLMError as e:
                    if re.search(r"HTTP 40[0-4]|квота", str(e)):
                        for f in pending:
                            f.cancel()
                        raise  # ключ, модель или квота — остальные пакеты упадут так же
                    last_error = str(e)
                    self._unchecked(results, batch, last_error[:200])
                    continue

                got: dict[str, dict] = {}
                for it in data.get("results") or []:
                    if isinstance(it, dict):
                        nums = _ids([it.get("id")])
                        rid = self._rid_of(nums[0]) if nums else None
                        if rid in ids and rid not in got:
                            got[rid] = it
                missing = []
                for r in batch:
                    it = got.get(r.id)
                    if it is None:
                        missing.append(r)
                        continue
                    results[r.id], fs = self._parse_req_result(doc, r, it)
                    findings.extend((k, f) for k, f in enumerate(fs))
                n_done += len(batch) - len(missing)
                self.log(f"      {n_done}/{len(reqs)} проверено")
                if missing:
                    again = [r for r in missing if r.id not in retried]
                    retried.update(r.id for r in missing)
                    if again:
                        submit(again)
                    self._unchecked(results, [r for r in missing if r not in again], "модель не вернула результат")
        if not any(rr.checked for rr in results.values()):
            raise LLMError(f"Ни одно требование не проверено: {last_error}")
        return results, findings

    def _unchecked(self, results: dict, batch: list[Requirement], reason: str) -> None:
        for r in batch:
            results[r.id] = ReqResult(r.id, checked=False)
            self._warn(f"{r.id} не проверено: {reason}")

    def _parse_req_result(self, doc: Document, r: Requirement, it: dict) -> tuple[ReqResult, list[Finding]]:
        assessment = it.get("assessment") if isinstance(it.get("assessment"), dict) else {}
        na = []
        for k, v in assessment.items():
            code = normalize_criterion(k, INDIVIDUAL_CODES)
            if code and str(v).strip().lower() in ("na", "n/a", "н/п", "неприменимо", "не применимо"):
                na.append(code)
        fs = []
        for iss in it.get("issues") or []:
            if not isinstance(iss, dict):
                continue
            related = [rid for rid in (self._rid_of(n) for n in _ids(iss.get("related"))) if rid and rid != r.id]
            f = self._finding(doc, iss, "requirement", INDIVIDUAL_CODES, [r.id] + list(dict.fromkeys(related)), r)
            if not (f.title or f.description):
                continue
            fs.append(f)
            if f.criterion in na:
                na.remove(f.criterion)
        rewrite = _str(it.get("rewrite"), 2000) or None
        if rewrite and rewrite.lower() in ("null", "none", "нет"):
            rewrite = None
        return ReqResult(r.id, True, sorted(set(na), key=INDIVIDUAL_CODES.index), rewrite if fs else None), fs

    # ------------------------------------------------------------------- set
    def check_set(self, doc: Document, signals: list[Signal]) -> dict:
        doc_rules = {"dup_id", "id_gap", "abbr", "placeholder", "unfilled_choice", "empty_cell"}
        sig_txt = "\n".join(f"- строка {s.start}: {s.message} — {', '.join(s.matches[:4])}"
                            for s in signals if s.rule in doc_rules) or "нет"
        return self._ask(prompts.set_prompt(self._doc_block(doc), sig_txt), "set", "set", schemas.SET_CHECK)

    def _set_result(self, fut: Future, doc: Document,
                    reqs: list[Requirement]) -> tuple[list[SetVerdict], list[Finding]]:
        try:
            data = fut.result()
        except LLMError as e:
            self._warn(f"Проверка набора не выполнена: {str(e)[:200]}")
            return [SetVerdict(c, "unknown", "не проверено: ошибка обращения к модели") for c in SET_CODES], []
        verdicts: dict[str, SetVerdict] = {}
        for a in data.get("assessment") or []:
            if not isinstance(a, dict):
                continue
            code = normalize_criterion(a.get("criterion"), SET_CODES)
            if code and code not in verdicts:
                st = str(a.get("status", "")).strip().lower()
                verdicts[code] = SetVerdict(code, "issue" if st.startswith(("issue", "fail", "наруш", "нет"))
                                            else "ok", _str(a.get("comment"), 800))
        set_verdicts = [verdicts.get(c) or SetVerdict(c, "unknown", "модель не дала оценку") for c in SET_CODES]
        findings = []
        for iss in data.get("issues") or []:
            if not isinstance(iss, dict):
                continue
            f = self._finding(doc, iss, "set", SET_CODES, [], None)
            if not (f.title or f.description):
                continue
            # затронутые требования — по строкам цитат (проверка набора шла параллельно нарезке)
            rids: list[str] = []
            for e in f.evidence:
                if e.match != "none" and e.start:
                    rids += [r.id for r in reqs if r.start <= e.end and r.end >= e.start]
            f.requirements = list(dict.fromkeys(rids))[:8]
            findings.append(f)
        return set_verdicts, findings

    # ---------------------------------------------------------------- verify
    @staticmethod
    def _premerge_duplicates(findings: list[Finding]) -> None:
        """Детерминированная склейка очевидных дублей до самопроверки (не зависит от квоты модели):
        одно противоречие, отмеченное у каждого из участвующих требований, — тот же критерий,
        тот же набор требований и пересекающиеся строки цитат."""
        def lines(f: Finding) -> set[int]:
            return {n for e in f.evidence if e.start and e.match != "none" for n in range(e.start, e.end + 1)}

        for j, g in enumerate(findings):
            if g.duplicate_of or len(g.requirements) < 2:
                continue
            for f in findings[:j]:
                if (not f.duplicate_of and f.scope == g.scope and f.criterion == g.criterion
                        and set(f.requirements) == set(g.requirements) and lines(f) & lines(g)):
                    g.duplicate_of = f.id
                    break

    @staticmethod
    def _verify_groups(findings: list[Finding], limit: int) -> list[list[Finding]]:
        """Кластеры связанных замечаний (общие требования или строки) — чтобы дубли попадали
        в один запрос самопроверки; затем кластеры упаковываются в запросы до limit замечаний."""
        parent = list(range(len(findings)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        owner: dict[str, int] = {}
        for i, f in enumerate(findings):
            keys = [f"r:{r}" for r in f.requirements[:3]]
            keys += [f"l:{n}" for e in f.evidence if e.start for n in range(e.start, min(e.end, e.start + 3) + 1)]
            for k in keys:
                if k in owner:
                    parent[find(i)] = find(owner[k])
                else:
                    owner[k] = i
        clusters: dict[int, list[Finding]] = {}
        for i, f in enumerate(findings):
            clusters.setdefault(find(i), []).append(f)
        groups: list[list[Finding]] = []
        for cl in sorted(clusters.values(), key=len, reverse=True):
            for k in range(0, len(cl), limit):
                part = cl[k:k + limit]
                target = next((g for g in groups if len(g) + len(part) <= limit), None)
                if target is None:
                    groups.append(list(part))
                else:
                    target.extend(part)
        order = {f.id: i for i, f in enumerate(findings)}
        return [sorted(g, key=lambda f: order[f.id]) for g in groups]

    def _verify_call(self, doc: Document, reqs_by_id: dict, catalog: str, part: list[Finding]) -> dict:
        blocks = []
        for f in part:
            req_txt = "; ".join(f"{rid} ({reqs_by_id[rid].doc_id or 'без номера'}, "
                                f"{doc.ref(reqs_by_id[rid].start, reqs_by_id[rid].end, False)})"
                                for rid in f.requirements if rid in reqs_by_id) or "весь набор"
            ev = "; ".join(f"{doc.ref(e.start, e.end, False) if e.start else 'место не найдено'}: «{e.quote[:200]}»"
                           for e in f.evidence)
            crit = BY_CODE[f.criterion]
            blocks.append(f"{f.id} | {'набор' if f.scope == 'set' else 'требование'} | {crit.code} {crit.name} | "
                          f"{f.severity}\n  Требования: {req_txt}\n  Суть: {f.title}. {f.description}\n"
                          f"  Цитаты: {ev}\n  Рекомендация: {f.recommendation}")
        ids = [f.id for f in part]
        prompt = prompts.verify_prompt(self._doc_block(doc), catalog, "\n\n".join(blocks), ids)
        return self._ask(prompt, f"verify_{ids[0]}", "verify", schemas.VERIFY)

    def verify_findings(self, doc: Document, reqs: list[Requirement], findings: list[Finding],
                        pool: ThreadPoolExecutor) -> None:
        by_id = {r.id: r for r in reqs}
        catalog = self._catalog(doc, reqs)
        fmap = {f.id: f for f in findings}
        index = {f.id: i for i, f in enumerate(findings)}
        groups = self._verify_groups(findings, VERIFY_PER_CALL)
        futures = {pool.submit(self._verify_call, doc, by_id, catalog, g): g for g in groups}
        for fut, part in futures.items():
            ids = {f.id for f in part}
            try:
                data = fut.result()
            except LLMError as e:
                self._warn(f"Самопроверка {min(ids)}…{max(ids)} не выполнена: {str(e)[:200]}")
                continue
            for v in data.get("verdicts") or []:
                if not isinstance(v, dict):
                    continue
                f = fmap.get(_did(v.get("id")))
                if f is None or f.id not in ids or f.status != "unverified":
                    continue
                verdict = str(v.get("verdict", "")).strip().lower()
                f.status = "rejected" if verdict.startswith(("rej", "откл")) else "confirmed"
                f.verify_note = _str(v.get("reason"), 500)
                if v.get("severity"):
                    sev = normalize_severity(v.get("severity"))
                    if sev != f.severity:
                        f.original_severity, f.severity = f.severity, sev
                        f.severity_changed_by.append("самопроверка")
                did = _did(v.get("duplicate_of"))
                if did in fmap and did != f.id and index[did] < index[f.id]:
                    f.duplicate_of = did
        # цепочки дублей сводим к корню; дубль отклонённого замечания — уже не дубль
        for f in findings:
            seen: set[str] = set()
            while f.duplicate_of and f.duplicate_of not in seen:
                seen.add(f.duplicate_of)
                target = fmap[f.duplicate_of]
                if target.status == "rejected":
                    f.duplicate_of = None
                elif target.duplicate_of:
                    f.duplicate_of = target.duplicate_of
                else:
                    break
            if f.status == "rejected":
                f.duplicate_of = None
        n_rej = sum(f.status == "rejected" for f in findings)
        n_dup = sum(bool(f.duplicate_of) for f in findings)
        self.log(f"      запросов: {len(groups)}; отклонено: {n_rej}, дубликатов: {n_dup}")

    # ------------------------------------------------------------- synthesis
    def synthesize(self, doc: Document, reqs: list[Requirement], findings: list[Finding],
                   set_verdicts: list[SetVerdict]) -> Synthesis:
        unique = [f for f in findings if f.unique]
        crit = [f for f in unique if f.severity == "critical"]
        major = [f for f in unique if f.severity == "major"]
        minor = [f for f in unique if f.severity == "minor"]
        dev = "Нет" if crit else ("Условно" if major else "Да")
        if any(f.criterion in TEST_BLOCKING for f in crit):
            test = "Нет"
        elif crit or any(f.criterion in TEST_BLOCKING for f in major):
            test = "Условно"
        else:
            test = "Да"

        def line(f: Finding) -> str:
            where = ", ".join(f.requirements) or "набор"
            return f"- {f.id} [{f.severity}, {f.criterion}] {where}: {f.title}. {f.recommendation[:200]}"

        top = crit + major
        sv = "\n".join(f"- {v.criterion} {BY_CODE[v.criterion].name}: {v.status} — {v.comment}" for v in set_verdicts)
        prompt = prompts.synth_prompt(
            title=doc.title, dev=dev, test=test, n_req=len(reqs), n_unique=len(unique), n_crit=len(crit),
            n_major=len(major), n_minor=len(minor), set_assessment=sv,
            findings="\n".join(line(f) for f in top[:80]) or "нет")
        valid = {f.id for f in unique}
        try:
            data = self._ask(prompt, "synthesis", "synthesis", schemas.SYNTHESIZE)
            fixes = []
            for fx in data.get("top_fixes") or []:
                if isinstance(fx, dict) and _str(fx.get("action")):
                    ids = [d for d in (_did(x) for x in fx.get("finding_ids") or []) if d in valid]
                    fixes.append({"action": _str(fx.get("action"), 800), "finding_ids": list(dict.fromkeys(ids))})
            return Synthesis(dev, test, _str(data.get("summary"), 1500), _str(data.get("dev_rationale"), 1000),
                             _str(data.get("test_rationale"), 1000), fixes[:10], "llm")
        except LLMError as e:
            self._warn(f"Итоговый вывод сформирован правилом (модель недоступна: {str(e)[:150]})")
            fixes = [{"action": f.recommendation or f.title, "finding_ids": [f.id]} for f in top[:8]]
            return Synthesis(dev, test,
                             f"Выделено требований: {len(reqs)}; уникальных замечаний: {len(unique)}, "
                             f"из них критичных: {len(crit)}.",
                             f"Критичных дефектов: {len(crit)}, существенных: {len(major)}.",
                             f"Критичных дефектов, мешающих проектированию тестов: "
                             f"{sum(f.criterion in TEST_BLOCKING for f in crit)}.", fixes, "rule")

    # -------------------------------------------------------------- coverage
    @staticmethod
    def _uncovered(doc: Document, reqs: list[Requirement]) -> list[int]:
        covered: set[int] = set()
        for r in reqs:
            covered.update(range(r.start, r.end + 1))
        sep = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
        out = []
        for ln in doc.lines:
            t = ln.text.strip()
            if not t or ln.is_heading or ln.no in covered or sep.match(t) or t.startswith("```") or t == "---":
                continue
            nxt = doc.line(ln.no + 1).text if ln.no < doc.line_count else ""
            if t.startswith("|") and sep.match(nxt.strip()):
                continue  # шапка таблицы
            out.append(ln.no)
        return out
