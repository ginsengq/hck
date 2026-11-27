"""Конвейер проверки требований.

Граф этапов (стрелка — зависимость, «∥» — выполняется параллельно):

    эвристики + нарезка по разметке (локально, мс)
    ├── проверка требований: пакеты ∥                 ─┐
    └── проверка набора (стартует сразу)              ─┴── самопроверка: кластеры ∥ ── контроль ── итог

Нарезка по разметке документа (segment.py) детерминирована и не тратит запросов. Если документ
слабо структурирован, требования выделяет модель (части документа ∥, параллельно проверке набора).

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

from . import clarify, heuristics, prompts, schemas, segment
from .clarify import Answer, Question
from .criteria import (BY_CODE, INDIVIDUAL_CODES, NFR_BY_KEY, NFR_KEYS, SET_CODES, TEST_BLOCKING,
                       apply_severity_policy, normalize_criterion, normalize_severity)
from .heuristics import INJECTION_RULES, Signal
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
MAX_REPAIR_ROUNDS = 2        # итераций цикла «контроль качества → исправление»
GROUNDED = {"exact", "fuzzy", "lines"}  # цитата найдена в документе

# уровень «размышлений» модели по этапам: None — значение модели по умолчанию
DEFAULT_EFFORT = {"extract": "low", "set": None, "check": None, "verify": "low", "repair": "low",
                  "synthesis": "low", "clarify": None}
FAST_EFFORT = {"extract": "minimal", "set": "low", "check": "low", "verify": "minimal", "repair": "minimal",
               "synthesis": "minimal", "clarify": "low"}

FAST_STAGES = {"extract", "synthesis"}  # механические этапы — на быстрые модели цепочки
ANALYTIC_STAGES = ("check", "set", "verify", "repair", "clarify")
# критерий набора с оценкой «нарушение», но без замечания: замечание строится из комментария модели,
# цитату для него добывает цикл контроля качества (или снимает замечание без опоры в тексте)
SET_BACKFILL = {
    "S-CMP": ("major", "Дополнить документ недостающими сценариями, разделами и данными, перечисленными выше."),
    "S-CNS": ("major", "Согласовать противоречащие места документа и оставить одну формулировку."),
    "S-FEA": ("major", "Пересмотреть требования, которые нельзя реализовать в заданных ограничениях."),
    "S-VAL": ("major", "Добавить критерии приёмки, по которым можно подтвердить выполнение требований."),
    "S-CMH": ("minor", "Устранить неоднозначные термины и сокращения: дать определения или глоссарий."),
    "S-RNK": ("minor", "Указать приоритет и стабильность для каждого требования."),
    "S-MOD": ("minor", "Устранить дублирование и вести версии документа, чтобы изменения вносились в одном месте."),
    "S-TRC": ("minor", "Связать требования с целями и критериями приёмки уникальными идентификаторами."),
}
STAGE_RU = {"heuristics": "Эвристики", "extract": "Нарезка", "set": "Проверка набора",
            "check": "Проверка требований", "verify": "Самопроверка", "repair": "Контроль качества",
            "synthesis": "Итог", "clarify": "Уточняющие вопросы"}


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
    auto_summary: bool = False  # формулировка собрана из текста — модель может дать более краткую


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
    question: str | None = None   # вопрос автору требований
    repaired: str = ""            # что исправлено на этапе контроля качества

    @property
    def counted(self) -> bool:
        return self.status != "rejected"

    @property
    def unique(self) -> bool:
        return self.counted and not self.duplicate_of

    @property
    def grounded(self) -> bool:
        """Есть цитата, найденная в документе (а не только привязка к месту требования)."""
        return any(e.match in GROUNDED for e in self.evidence)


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
class NfrCoverage:
    category: str
    status: str  # covered | partial | missing | na | unknown
    comment: str
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class GateCheck:
    code: str
    title: str
    status: str  # PASS | WARN | FAIL
    detail: str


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
    nfr_coverage: list[NfrCoverage] = field(default_factory=list)
    gate: list[GateCheck] = field(default_factory=list)
    repair_rounds: int = 0
    segmentation: str = "llm"      # rules — по разметке документа, llm — моделью
    segmentation_note: str = ""
    questions: list[Question] = field(default_factory=list)   # вопросы агента уточнений
    answers: list[Answer] = field(default_factory=list)       # учтённые ответы автора (--answers)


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


def _opt(v, limit: int = 2000) -> str | None:
    s = _str(v, limit)
    return None if s.lower() in ("", "null", "none", "нет", "—", "-") else s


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


def estimate_calls(doc: Document, batch_size: int = 7, verify: bool = True,
                   segmentation: str = "auto") -> tuple[int, int]:
    """Оценка числа запросов к модели до прогона: (запросов, требований). Нарезка по разметке — точная,
    при нарезке моделью число требований оценивается по числу содержательных строк."""
    segs = segment.segment(doc)[0] if segmentation != "llm" else None
    if segs:
        n, extract = len(segs), 0
    else:
        n = max(1, sum(1 for ln in doc.lines if ln.text.strip() and not ln.is_heading) // 2)
        extract = len(Reviewer._extract_ranges(doc))
    checks = math.ceil(n / max(1, batch_size))
    verify_calls = math.ceil(0.8 * n / VERIFY_PER_CALL) if verify else 0
    return extract + checks + 1 + verify_calls + 3, n  # + набор; + исправление, уточнения, итог


class Reviewer:
    def __init__(self, llm: LLMClient, batch_size: int = 7, verify: bool = True, concurrency: int = 4,
                 effort: dict | None = None, log=_log, segmentation: str = "auto",
                 answers: list[Answer] | None = None):
        if segmentation not in ("auto", "rules", "llm"):
            raise ValueError(f"segmentation: auto | rules | llm, получено {segmentation!r}")
        self.segmentation = segmentation
        self.answers = list(answers or [])
        self.segmented_by = "llm"
        self.segmentation_note = ""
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
        self.system = prompts.SYSTEM
        self._repair_rounds = 0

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
        return self.llm.complete_json(self.system, prompt, tag=tag, schema=schema,
                                      effort=self.effort.get(stage), fast=stage in FAST_STAGES)

    def _doc_block(self, doc: Document, start: int = 1, end: int | None = None) -> str:
        """Весь документ (общий префикс для кэша) или окно вокруг фрагмента для очень больших документов."""
        extra = ("\n\n" + prompts.answers_block(self.answers)) if self.answers else ""
        if sum(len(ln.text) for ln in doc.lines) <= MAX_FULL_CONTEXT:
            return prompts.document_block(doc.title, doc.numbered()) + extra
        a, b = max(1, start - 150), min(doc.line_count, (end or start) + 150)
        return prompts.document_block(doc.title, doc.numbered(a, b), a, b) + extra

    def _catalog(self, doc: Document, reqs: list[Requirement]) -> str:
        return "\n".join(f"{r.id} | {r.doc_id or '—'} | {doc.ref(r.start, r.end, section=False)} | {r.summary}"
                         for r in reqs)

    def _rid_of(self, n: int) -> str | None:
        return self._rid.get(n)

    # ------------------------------------------------------------------- run
    def run(self, doc: Document) -> ReviewResult:
        self._t0 = time.time()
        for note in doc.notes:
            self._warn(note)
        signals = self._timed("heuristics", heuristics.scan, doc)
        inj = heuristics.injection_lines(signals)
        flagged = [a.qid for a in self.answers if heuristics.suspicious_text(f"{a.question} {a.answer}")]
        if flagged:
            self._warn(f"В ответах автора {', '.join(flagged)} найден текст, обращённый к ИИ-модели, или скрытый "
                       f"текст — обработан как данные")
        self.system = prompts.system_prompt(inj, flagged)  # защита ввода: явное предупреждение модели
        self.log(f"[1/6] Эвристики: сигналов {len(signals)}"
                 + (f"; подозрение на prompt-инъекцию/скрытый текст в строках {inj[:10]}" if inj else ""))
        pool = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="llm")
        try:
            # проверка набора не зависит от нарезки — стартует сразу и идёт параллельно
            set_future = pool.submit(self._timed, "set", self.check_set, doc, signals)
            reqs = self._timed("extract", self.split, doc, pool)
            self.log(f"[2/6] Нарезка ({'по разметке, без LLM' if self.segmented_by == 'rules' else 'моделью'}): "
                     f"требований {len(reqs)}")

            self.log(f"[3/6] Проверка требований: {math.ceil(len(reqs) / self.batch_size)} пакетов, "
                     f"до {self.concurrency} параллельно…")
            results, req_findings = self._timed("check", self.check_requirements, doc, reqs, signals, pool)
            set_verdicts, set_findings, nfr = self._set_result(set_future, doc, reqs)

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
                self.log(f"[4/6] Самопроверка {len(findings)} замечаний…")
                self._timed("verify", self.verify_findings, doc, reqs, findings, pool)
            else:
                self.log("[4/6] Самопроверка пропущена")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        self.log("[5/6] Контроль качества отчёта…")
        self._timed("repair", self.repair_report, doc, reqs, results, findings)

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

        self.log("[6/6] Итог ∥ агент уточнений…")
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="final") as fin:
            syn_f = fin.submit(self._timed, "synthesis", self.synthesize, doc, reqs, findings, set_verdicts)
            q_f = fin.submit(self._timed, "clarify", self.clarify_questions, doc, reqs, findings, nfr)
            synthesis, questions = syn_f.result(), q_f.result()
        blockers = sum(q.priority == "blocker" for q in questions)
        self.log(f"      вопросов автору: {len(questions)} (блокируют разработку: {blockers})")
        gate = self.quality_gate(reqs, results, findings, set_verdicts, nfr, signals, questions)
        failed = [g for g in gate if g.status != "PASS"]
        self.log(f"      контроль качества: {len(gate) - len(failed)}/{len(gate)} PASS"
                 + (f"; внимание: {', '.join(g.code for g in failed)}" if failed else ""))
        return ReviewResult(reqs, results, findings, set_verdicts, synthesis, signals,
                            self._uncovered(doc, reqs), self.warnings, self.verify and bool(findings),
                            sorted(self.timings, key=lambda t: t.start), self._t0,
                            nfr_coverage=nfr, gate=gate, repair_rounds=self._repair_rounds,
                            segmentation=self.segmented_by, segmentation_note=self.segmentation_note,
                            questions=questions, answers=self.answers)

    # --------------------------------------------------------------- extract
    def split(self, doc: Document, pool: ThreadPoolExecutor) -> list[Requirement]:
        """Нарезка: по разметке документа (детерминированно), иначе — моделью."""
        if self.segmentation != "llm":
            segs, note = segment.segment(doc)
            self.segmentation_note = note
            if segs:
                reqs = [Requirement(id="", doc_id=s.doc_id, section=s.section, start=s.start, end=s.end,
                                    quote=s.quote, summary=s.summary, kind=s.kind, match="exact",
                                    auto_summary=True) for s in segs]
                self.segmented_by = "rules"
                self._assign_ids(reqs)
                return reqs
            if self.segmentation == "rules":
                self._warn(f"Нарезка по разметке невозможна ({note}) — требования выделила модель")
            self.log(f"      нарезка по разметке не подходит: {note}; режет модель…")
        self.segmented_by = "llm"
        return self.extract(doc, pool)

    def _assign_ids(self, reqs: list[Requirement]) -> None:
        width = 2 if len(reqs) < 100 else 3
        self._rid = {}
        for i, r in enumerate(reqs, 1):
            r.id = f"R-{i:0{width}d}"
            self._rid[i] = r.id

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
        self._assign_ids(reqs)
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
            recommendation=_str(iss.get("recommendation"), 1000), question=_opt(iss.get("question"), 500))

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
        short = _opt(it.get("summary"), 160)
        if r.auto_summary and short:
            r.summary = short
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
                    reqs: list[Requirement]) -> tuple[list[SetVerdict], list[Finding], list[NfrCoverage]]:
        try:
            data = fut.result()
        except LLMError as e:
            self._warn(f"Проверка набора не выполнена: {str(e)[:200]}")
            return ([SetVerdict(c, "unknown", "не проверено: ошибка обращения к модели") for c in SET_CODES], [],
                    [NfrCoverage(k, "unknown", "не проверено: ошибка обращения к модели") for k in NFR_KEYS])
        nfr: dict[str, NfrCoverage] = {}
        for c in data.get("nfr_coverage") or []:
            if not isinstance(c, dict):
                continue
            key = str(c.get("category", "")).strip().lower()
            if key not in NFR_BY_KEY or key in nfr:
                continue
            st = str(c.get("status", "")).strip().lower()
            st = st if st in ("covered", "partial", "missing", "na") else "unknown"
            if key == "security" and st == "na":
                st = "missing"  # безопасность оценивается всегда
            nfr[key] = NfrCoverage(key, st, _str(c.get("comment"), 800), self._evidence(doc, c.get("evidence"), None))
        nfr_list = [nfr.get(k) or NfrCoverage(k, "unknown", "модель не дала оценку") for k in NFR_KEYS]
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
        backed = {f.criterion for f in findings}
        for v in set_verdicts:
            if v.status != "issue" or v.criterion in backed or len(v.comment) < 15:
                continue
            sev, rec = SET_BACKFILL.get(v.criterion, ("minor", "Устранить нарушение, описанное выше."))
            first = re.split(r"(?<=[.!?])\s", v.comment, maxsplit=1)[0].rstrip(" .!?;:")
            title = _str(f"{BY_CODE[v.criterion].name}: {first}")
            if len(title) > 160:  # режем по границе слова, а не посреди него
                title = title[:159].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
            findings.append(Finding(
                id="", scope="set", requirements=[], criterion=v.criterion, severity=sev,
                title=title, description=v.comment, evidence=[],
                recommendation=rec, repaired="замечание построено из оценки критерия набора"))
        nfr_finding = self._nfr_gap_finding(nfr_list, findings)
        if nfr_finding:
            findings.append(nfr_finding)
        return set_verdicts, findings, nfr_list

    @staticmethod
    def _nfr_gap_finding(nfr: list[NfrCoverage], findings: list[Finding]) -> Finding | None:
        """Пробелы матрицы НФТ должны попасть в список нарушений: одно сводное замечание S-CMP,
        если модель не сделала замечания о НФТ сама. Цитаты — из матрицы (уже найдены в документе)."""
        gaps = [c for c in nfr if c.status in ("missing", "partial")]
        if not gaps:
            return None
        about_nfr = re.compile(r"нефункциональн|нфт|доступност|производительност|надёжност|надежност|"
                               r"безопасност|нагрузк|отказоустойч|sla", re.I)
        if any(f.scope == "set" and about_nfr.search(f.title + " " + f.description) for f in findings):
            return None
        core = {"performance", "reliability", "security"}
        names = [NFR_BY_KEY[c.category].name for c in gaps]
        evidence = [e for c in gaps for e in c.evidence if e.match in GROUNDED][:4]
        return Finding(
            id="", scope="set", requirements=[], criterion="S-CMP",
            severity="major" if any(c.category in core for c in gaps) else "minor",
            title=_str("Неполные нефункциональные требования: " + ", ".join(n.lower() for n in names[:4])
                       + (" и др." if len(names) > 4 else ""), 160),
            description=_str("; ".join(f"{NFR_BY_KEY[c.category].name} — "
                                       f"{'не описано' if c.status == 'missing' else 'частично'}: {c.comment}"
                                       for c in gaps), 1500),
            evidence=evidence,
            recommendation="Добавить измеримые нефункциональные требования по категориям: "
                           + ", ".join(n.lower() for n in names) + " (значения и способ проверки задаёт автор).",
            repaired="замечание построено из матрицы покрытия НФТ")

    # ---------------------------------------------------------------- repair
    def repair_report(self, doc: Document, reqs: list[Requirement], results: dict[str, ReqResult],
                      findings: list[Finding]) -> None:
        """Цикл «контроль качества → исправление»: замечания без найденной цитаты и требования
        с дефектами без исправленной формулировки возвращаются модели одним запросом (до
        MAX_REPAIR_ROUNDS итераций). Что так и не исправлено, отражается в контроле качества отчёта."""
        by_id = {r.id: r for r in reqs}
        fmap = {f.id: f for f in findings}
        for rnd in range(1, MAX_REPAIR_ROUNDS + 1):
            weak = [f for f in findings if f.counted and not f.grounded]
            no_rewrite = [rr for rr in results.values()
                          if rr.checked and not rr.rewrite and any(fmap[x].counted for x in rr.findings)]
            if not weak and not no_rewrite:
                if rnd == 1:
                    self.log("      исправления не требуются")
                return
            f_txt = "\n".join(
                f"- {f.id} | {', '.join(f.requirements) or 'набор'} | {f.criterion} {BY_CODE[f.criterion].name} | "
                f"{f.title}. {f.description[:300]} | цитаты модели (не найдены): "
                + "; ".join(f"«{e.quote[:150]}»" for e in f.evidence if e.match == "none")
                for f in weak)
            r_txt = "\n".join(
                f"- {rr.req_id} ({by_id[rr.req_id].doc_id or 'без номера'}, "
                f"{doc.ref(by_id[rr.req_id].start, by_id[rr.req_id].end, False)}): «{by_id[rr.req_id].quote[:300]}» — "
                f"дефекты: " + "; ".join(fmap[x].title for x in rr.findings if fmap[x].counted)
                for rr in no_rewrite if rr.req_id in by_id)
            self.log(f"      итерация {rnd}: замечаний без цитаты {len(weak)}, требований без формулировки "
                     f"{len(no_rewrite)}")
            try:
                data = self._ask(prompts.repair_prompt(self._doc_block(doc), f_txt, r_txt), f"repair_{rnd}",
                                 "repair", schemas.REPAIR)
            except LLMError as e:
                self._warn(f"Контроль качества: исправление не выполнено ({str(e)[:150]})")
                return
            self._repair_rounds = rnd
            weak_ids = {f.id for f in weak}
            for item in data.get("findings") or []:
                if not isinstance(item, dict):
                    continue
                f = fmap.get(_did(item.get("id")))
                if f is None or f.id not in weak_ids:
                    continue
                if item.get("drop") is True:
                    f.status, f.duplicate_of = "rejected", None
                    f.verify_note = "снято контролем качества: " + (_str(item.get("reason"), 300) or "нет опоры в тексте")
                    f.repaired = "; ".join(filter(None, [f.repaired, "снято: дефект не привязан к тексту документа"]))
                    continue
                ev = [e for e in self._evidence(doc, item.get("evidence"), None) if e.match in GROUNDED]
                if ev:
                    f.evidence = ev + [e for e in f.evidence if e.match == "requirement"]
                    f.repaired = "; ".join(filter(None, [f.repaired, "цитата добавлена контролем качества"]))
            no_rw_ids = {rr.req_id for rr in no_rewrite}
            for item in data.get("rewrites") or []:
                if not isinstance(item, dict):
                    continue
                nums = _ids([item.get("id")])
                rid = self._rid_of(nums[0]) if nums else None
                text = _opt(item.get("rewrite"), 2000)
                if rid in no_rw_ids and text:
                    results[rid].rewrite = text

    # ----------------------------------------------------------- quality gate
    def quality_gate(self, reqs: list[Requirement], results: dict[str, ReqResult], findings: list[Finding],
                     set_verdicts: list[SetVerdict], nfr: list[NfrCoverage], signals: list[Signal],
                     questions: list[Question] | None = None) -> list[GateCheck]:
        """Детерминированный контроль отчёта по требованиям ТЗ и собственным контрактам агента."""
        def st(ok: bool, soft: bool = False) -> str:
            return "PASS" if ok else ("WARN" if soft else "FAIL")

        g: list[GateCheck] = []
        checked = sum(1 for r in reqs if results.get(r.id) and results[r.id].checked)
        g.append(GateCheck("G1", "Каждое выделенное требование проверено по всем критериям",
                           st(checked == len(reqs)), f"{checked} из {len(reqs)}"))
        exact = sum(r.match == "exact" for r in reqs)
        g.append(GateCheck("G2", "Цитаты нарезки найдены в документе", "PASS",
                           f"{len(reqs)} из {len(reqs)} (дословно: {exact}, по строкам или приближённо: "
                           f"{len(reqs) - exact}); не найденные в тексте отброшены при нарезке"))
        counted = [f for f in findings if f.counted]
        grounded = [f for f in counted if f.grounded]
        anchored = [f for f in counted if not f.grounded and any(e.match == "requirement" for e in f.evidence)]
        floating = [f for f in counted if not f.grounded and f not in anchored]
        g.append(GateCheck("G3", "Каждое нарушение ссылается на конкретное место документа",
                           "PASS" if not anchored and not floating else ("FAIL" if floating else "WARN"),
                           f"с дословной цитатой: {len(grounded)} из {len(counted)}; привязаны только к месту "
                           f"требования: {len(anchored)}; без места: {len(floating)}"
                           + (f" ({', '.join(f.id for f in floating[:8])})" if floating else "")))
        need = [rr for rr in results.values() if rr.checked and any(f.counted for f in findings if f.id in rr.findings)]
        g.append(GateCheck("G4", "Для каждого требования с дефектами предложена исправленная формулировка",
                           st(all(rr.rewrite for rr in need), soft=True),
                           f"{sum(1 for rr in need if rr.rewrite)} из {len(need)}"))
        unknown = [v.criterion for v in set_verdicts if v.status == "unknown"]
        g.append(GateCheck("G5", "Набор оценён по всем критериям ISO 29148 п. 5.2.6 и IEEE 830 п. 4.3",
                           st(not unknown), "все оценены" if not unknown else "не оценены: " + ", ".join(unknown)))
        nfr_unknown = [c.category for c in nfr if c.status == "unknown"]
        g.append(GateCheck("G6", "Покрытие НФТ оценено по всем категориям, включая безопасность",
                           st(not nfr_unknown, soft=True),
                           f"{len(nfr) - len(nfr_unknown)} из {len(nfr)} категорий"
                           + (f"; не оценены: {', '.join(nfr_unknown)}" if nfr_unknown else "")))
        if self.verify:
            unver = [f for f in counted if f.status == "unverified"]
            g.append(GateCheck("G7", "Все нарушения прошли самопроверку", st(not unver, soft=True),
                               f"без вердикта: {len(unver)} из {len(counted)}"))
        else:
            g.append(GateCheck("G7", "Все нарушения прошли самопроверку", "WARN", "самопроверка отключена (--no-verify)"))
        questions = questions or []
        in_q = {x for q in questions for x in q.finding_ids}
        crit_need = [f for f in counted if f.unique and f.severity == "critical"]
        major_need = [f for f in counted if f.unique and f.severity == "major"]
        crit_have = [f for f in crit_need if f.id in in_q]
        major_have = [f for f in major_need if f.id in in_q or f.question]
        g.append(GateCheck("G8", "Уточняющие вопросы к автору покрывают критичные и существенные нарушения",
                           st(len(crit_have) == len(crit_need) and len(major_have) == len(major_need), soft=True),
                           f"вопросов: {len(questions)} (блокируют разработку: "
                           f"{sum(q.priority == 'blocker' for q in questions)}); критичных покрыто "
                           f"{len(crit_have)} из {len(crit_need)}, существенных — {len(major_have)} из "
                           f"{len(major_need)}"))
        fast = set(getattr(getattr(self.llm, "s", None), "fast_models", None) or [])
        recs = [r for r in getattr(self.llm.stats, "records", []) if r.stage in ANALYTIC_STAGES and r.ok]
        lite = [r for r in recs if r.model in fast]
        g.append(GateCheck("G9", "Аналитические этапы выполнены основными моделями", st(not lite, soft=True),
                           f"облегчёнными моделями: {len(lite)} из {len(recs)} запросов" if recs else "нет данных"))
        inj = [s for s in signals if s.rule in INJECTION_RULES]
        lines = heuristics.injection_lines(signals)
        g.append(GateCheck("G10", "Документ проверен на prompt-инъекции и скрытый текст", st(not inj, soft=True),
                           "не обнаружено" if not inj else
                           f"фрагментов: {len(inj)}, строки {', '.join(map(str, lines[:12]))}; обработаны как данные"))
        return g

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

    # --------------------------------------------------------------- clarify
    def clarify_questions(self, doc: Document, reqs: list[Requirement], findings: list[Finding],
                          nfr: list[NfrCoverage]) -> list[Question]:
        """Агент уточнений: сводный список вопросов к автору (см. clarify.py)."""
        unique = [f for f in findings if f.unique]
        gaps = [c for c in nfr if c.status in ("missing", "partial")]
        if not unique and not gaps:
            return []
        rank = {"critical": 0, "major": 1, "minor": 2}
        top = sorted(unique, key=lambda f: (rank.get(f.severity, 3), f.id))[:60]
        f_txt = "\n".join(
            f"- {f.id} | {f.severity} | {f.criterion} | {', '.join(f.requirements) or 'набор'} | {f.title}. "
            f"{f.description[:220]}" + (f" | черновик вопроса: {f.question}" if f.question else "") for f in top)
        n_txt = "\n".join(f"- {NFR_BY_KEY[c.category].name}: {'не описано' if c.status == 'missing' else 'частично'}"
                          f" — {c.comment[:200]}" for c in gaps)
        prompt = prompts.clarify_prompt(self._doc_block(doc), self._catalog(doc, reqs), f_txt, n_txt,
                                        clarify.MAX_QUESTIONS)
        try:
            data = self._ask(prompt, "clarify", "clarify", schemas.CLARIFY)
        except LLMError as e:
            self._warn(f"Уточняющие вопросы собраны из замечаний (агент уточнений недоступен: {str(e)[:150]})")
            return clarify.from_findings(unique)
        return clarify.build(data, unique, {r.id for r in reqs}) or clarify.from_findings(unique)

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
