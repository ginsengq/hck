"""Конвейер проверки: эвристики → нарезка → проверка требований → проверка набора →
самопроверка → итог."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field

from . import heuristics, prompts
from .criteria import (BY_CODE, INDIVIDUAL_CODES, SET_CODES, TEST_BLOCKING, normalize_criterion,
                       normalize_severity)
from .heuristics import Signal
from .llm import LLMClient, LLMError, LLMTruncated
from .loader import Document, Location, clean_inline, normalize

KINDS_RU = {
    "business": "Бизнес-цель", "functional": "Функциональное", "nonfunctional": "Нефункциональное",
    "ui": "UI", "process": "Процесс", "architecture": "Архитектура", "data": "Данные",
    "integration": "Интеграция", "api": "API", "acceptance": "Критерий приёмки", "constraint": "Ограничение",
}
MAX_FULL_CONTEXT = 300_000  # символов: больше — передаём окно вокруг пакета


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


def _ids(v) -> list[str]:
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


class Reviewer:
    def __init__(self, llm: LLMClient, batch_size: int = 6, verify: bool = True,
                 chunk_chars: int = 24000, log=_log):
        self.llm = llm
        self.batch_size = max(1, batch_size)
        self.verify = verify
        self.chunk_chars = chunk_chars
        self.log = log
        self.warnings: list[str] = []
        self._rid: dict[int, str] = {}

    # ------------------------------------------------------------------ run
    def run(self, doc: Document) -> ReviewResult:
        self.log("[1/6] Эвристический анализ текста…")
        signals = heuristics.scan(doc)
        self.log(f"      сигналов: {len(signals)}")

        self.log("[2/6] Нарезка требований (LLM)…")
        reqs = self.extract(doc)
        self.log(f"      выделено требований: {len(reqs)}")

        self.log("[3/6] Проверка каждого требования (LLM)…")
        results, req_findings = self.check_requirements(doc, reqs, signals)

        self.log("[4/6] Проверка набора требований (LLM)…")
        set_verdicts, set_findings = self.check_set(doc, reqs, req_findings, signals)

        order = {r.id: i for i, r in enumerate(reqs)}
        req_findings.sort(key=lambda f: order.get(f.requirements[0], 10 ** 6))
        findings = req_findings + set_findings
        for i, f in enumerate(findings, 1):
            f.id = f"D-{i:03d}"
        for f in req_findings:
            results[f.requirements[0]].findings.append(f.id)

        if self.verify and findings:
            self.log("[5/6] Самопроверка замечаний (LLM)…")
            self.verify_findings(doc, reqs, findings)
        else:
            self.log("[5/6] Самопроверка пропущена")

        for v in set_verdicts:
            if any(f.counted and f.scope == "set" and f.criterion == v.criterion
                   and f.severity in ("critical", "major") for f in set_findings):
                v.status = "issue"
        for rr in results.values():
            if not any(f.counted for f in findings if f.id in rr.findings):
                rr.rewrite = None

        self.log("[6/6] Итог и приоритеты (LLM)…")
        synthesis = self.synthesize(doc, reqs, findings, set_verdicts)
        return ReviewResult(reqs, results, findings, set_verdicts, synthesis, signals,
                            self._uncovered(doc, reqs), self.warnings, self.verify and bool(findings))

    # ------------------------------------------------------------- context
    def _doc_block(self, doc: Document, start: int = 1, end: int | None = None) -> str:
        total = sum(len(ln.text) for ln in doc.lines)
        if total <= MAX_FULL_CONTEXT:
            return prompts.document_block(doc.title, doc.numbered())
        a = max(1, start - 150)
        b = min(doc.line_count, (end or start) + 150)
        return prompts.document_block(doc.title, doc.numbered(a, b), a, b)

    def _catalog(self, doc: Document, reqs: list[Requirement]) -> str:
        return "\n".join(f"{r.id} | {r.doc_id or '—'} | {doc.ref(r.start, r.end, section=False)} | {r.summary}"
                         for r in reqs)

    def _rid_of(self, n: int) -> str | None:
        return self._rid.get(n)

    # ------------------------------------------------------------- extract
    def extract(self, doc: Document) -> list[Requirement]:
        raw: list[dict] = []
        chunks = doc.chunks(self.chunk_chars)
        for a, b in chunks:
            whole = (a, b) == (1, doc.line_count)
            block = prompts.document_block(doc.title, doc.numbered(a, b), a, None if whole else b)
            data = self.llm.complete_json(prompts.SYSTEM, prompts.EXTRACT.format(document=block), tag=f"extract_{a}")
            items = data.get("requirements") or data.get("items") or []
            raw.extend(it for it in items if isinstance(it, dict))
            if len(chunks) > 1:
                self.log(f"      строки {a}–{b}: {len(items)}")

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
                self.warnings.append(f"Нарезка: требование «{quote[:80]}» не найдено в документе и пропущено")
                continue
            if loc.match != "exact" or not quote:
                quote = clean_inline(" ".join(doc.line(i).text for i in range(loc.start, loc.end + 1)))
            quote = clean_inline(quote)
            key = (loc.start, loc.end, normalize(quote)[:80])
            if key in seen:
                continue
            seen.add(key)
            kind = _str(it.get("kind"), 40).lower()
            found.append((loc.start, order, Requirement(
                id="", doc_id=_clean_id(it.get("doc_id")),
                section=doc.line(loc.start).section or _str(it.get("section"), 200),
                start=loc.start, end=loc.end, quote=quote[:600], summary=_str(it.get("summary"), 300),
                kind=kind if kind in KINDS_RU else "functional", match=loc.match)))
        found.sort(key=lambda t: (t[0], t[1]))
        reqs = [t[2] for t in found]
        width = 2 if len(reqs) < 100 else 3
        self._rid = {}
        for i, r in enumerate(reqs, 1):
            r.id = f"R-{i:0{width}d}"
            self._rid[i] = r.id
        if not reqs:
            raise LLMError("Модель не выделила ни одного требования — проверьте документ и модель")
        return reqs

    # ---------------------------------------------------------- evidence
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
            self.warnings.append(f"Неизвестный критерий «{iss.get('criterion')}» заменён на {crit}")
        return Finding(
            id="", scope=scope, requirements=reqs_ids, criterion=crit,
            severity=normalize_severity(iss.get("severity")), title=_str(iss.get("title"), 200),
            description=_str(iss.get("description"), 1500),
            evidence=self._evidence(doc, iss.get("evidence"), fallback),
            recommendation=_str(iss.get("recommendation"), 1000))

    # ------------------------------------------------------ requirements
    def check_requirements(self, doc: Document, reqs: list[Requirement], signals: list[Signal]):
        catalog = self._catalog(doc, reqs)
        results: dict[str, ReqResult] = {}
        findings: list[Finding] = []
        queue = [reqs[i:i + self.batch_size] for i in range(0, len(reqs), self.batch_size)]
        retried: set[str] = set()
        n_done, last_error = 0, "модель не вернула результаты"
        while queue:
            batch = queue.pop(0)
            batch_txt = "\n\n".join(
                f"[{r.id}] ID в документе: {r.doc_id or 'нет'}; {doc.ref(r.start, r.end)}; тип: {r.kind}\n"
                f"Текст: «{r.quote}»\n"
                f"Подсказки эвристик: {heuristics.describe(heuristics.for_lines(signals, r.start, r.end))}"
                for r in batch)
            ids = [r.id for r in batch]
            prompt = prompts.check_prompt(self._doc_block(doc, batch[0].start, batch[-1].end), catalog,
                                          batch_txt, ids)
            try:
                data = self.llm.complete_json(prompts.SYSTEM, prompt, tag=f"check_{ids[0]}")
            except LLMTruncated:
                if len(batch) > 1:
                    mid = len(batch) // 2
                    queue[:0] = [batch[:mid], batch[mid:]]
                    self.log(f"      ответ обрезан — делю пакет {ids[0]}…{ids[-1]}")
                    continue
                self._unchecked(results, batch, "ответ модели обрезан по лимиту токенов")
                continue
            except LLMError as e:
                if re.search(r"HTTP 40[0-4]|квота", str(e)):
                    raise  # ключ, модель или квота — следующие пакеты упадут так же
                last_error = str(e)
                self._unchecked(results, batch, last_error[:200])
                continue

            items = data.get("results") or data.get("items") or []
            got: dict[str, dict] = {}
            for it in items:
                if not isinstance(it, dict):
                    continue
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
                findings.extend(fs)
            n_done += len(batch) - len(missing)
            self.log(f"      {n_done}/{len(reqs)} проверено")
            if missing:
                again = [r for r in missing if r.id not in retried]
                retried.update(r.id for r in missing)
                if again:
                    queue.insert(0, again)
                self._unchecked(results, [r for r in missing if r not in again], "модель не вернула результат")
        if not any(rr.checked for rr in results.values()):
            raise LLMError(f"Ни одно требование не проверено: {last_error}")
        return results, findings

    def _unchecked(self, results: dict, batch: list[Requirement], reason: str) -> None:
        for r in batch:
            results[r.id] = ReqResult(r.id, checked=False)
            self.warnings.append(f"{r.id} не проверено: {reason}")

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

    # ---------------------------------------------------------------- set
    def check_set(self, doc: Document, reqs: list[Requirement], req_findings: list[Finding], signals: list[Signal]):
        findings_txt = "\n".join(f"- {f.requirements[0]} [{f.criterion}, {f.severity}] {f.title}"
                                 for f in req_findings) or "нет"
        doc_rules = {"dup_id", "id_gap", "abbr", "placeholder", "unfilled_choice", "empty_cell"}
        sig_txt = "\n".join(f"- строка {s.start}: {s.message} — {', '.join(s.matches[:4])}"
                            for s in signals if s.rule in doc_rules) or "нет"
        prompt = prompts.set_prompt(self._doc_block(doc), self._catalog(doc, reqs), findings_txt, sig_txt)
        try:
            data = self.llm.complete_json(prompts.SYSTEM, prompt, tag="set_check")
        except LLMError as e:
            self.warnings.append(f"Проверка набора не выполнена: {str(e)[:200]}")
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

        by_id = {r.id: r for r in reqs}
        findings = []
        for iss in data.get("issues") or []:
            if not isinstance(iss, dict):
                continue
            rids = [rid for rid in (self._rid_of(n) for n in _ids(iss.get("requirements"))) if rid]
            rids = list(dict.fromkeys(rids))
            f = self._finding(doc, iss, "set", SET_CODES, rids, by_id.get(rids[0]) if rids else None)
            if f.title or f.description:
                findings.append(f)
        return set_verdicts, findings

    # ------------------------------------------------------------- verify
    def verify_findings(self, doc: Document, reqs: list[Requirement], findings: list[Finding], per_call: int = 40):
        by_id = {r.id: r for r in reqs}
        fmap = {f.id: f for f in findings}
        index = {f.id: i for i, f in enumerate(findings)}
        for k in range(0, len(findings), per_call):
            part = findings[k:k + per_call]
            blocks = []
            for f in part:
                req_txt = "; ".join(f"{rid} ({by_id[rid].doc_id or 'без номера'}, {doc.ref(by_id[rid].start, by_id[rid].end, False)}): "
                                    f"«{by_id[rid].quote[:160]}»" for rid in f.requirements if rid in by_id) or "весь набор"
                ev = "; ".join(f"{doc.ref(e.start, e.end, False) if e.start else 'место не найдено'}: «{e.quote[:200]}»"
                               for e in f.evidence)
                crit = BY_CODE[f.criterion]
                blocks.append(f"{f.id} | {'набор' if f.scope == 'set' else 'требование'} | {crit.code} {crit.name} | "
                              f"{f.severity}\n  Требования: {req_txt}\n  Суть: {f.title}. {f.description}\n"
                              f"  Цитаты: {ev}\n  Рекомендация: {f.recommendation}")
            ids = [f.id for f in part]
            try:
                data = self.llm.complete_json(prompts.SYSTEM, prompts.verify_prompt(self._doc_block(doc), "\n\n".join(blocks), ids),
                                              tag=f"verify_{ids[0]}")
            except LLMError as e:
                self.warnings.append(f"Самопроверка {ids[0]}…{ids[-1]} не выполнена: {str(e)[:200]}")
                continue
            for v in data.get("verdicts") or data.get("items") or []:
                if not isinstance(v, dict):
                    continue
                m = re.search(r"D-?(\d+)", str(v.get("id", "")), re.I)
                f = fmap.get(f"D-{int(m.group(1)):03d}") if m else None
                if f is None or f.id not in ids or f.status != "unverified":
                    continue
                verdict = str(v.get("verdict", "")).strip().lower()
                f.status = "rejected" if verdict.startswith(("rej", "откл")) else "confirmed"
                f.verify_note = _str(v.get("reason"), 500)
                if v.get("severity"):
                    sev = normalize_severity(v.get("severity"))
                    if sev != f.severity:
                        f.original_severity, f.severity = f.severity, sev
                dm = re.search(r"D-?(\d+)", str(v.get("duplicate_of") or ""), re.I)
                if dm:
                    did = f"D-{int(dm.group(1)):03d}"
                    if did in fmap and did != f.id and index[did] < index[f.id]:
                        f.duplicate_of = did
        # цепочки дублей сводим к корню; дубль отклонённого замечания — уже не дубль
        for f in findings:
            seen = set()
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
        self.log(f"      отклонено: {n_rej}, дубликатов: {n_dup}")

    # ---------------------------------------------------------- synthesis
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
        prompt = prompts.SYNTHESIZE.format(
            title=doc.title, dev=dev, test=test, n_req=len(reqs), n_unique=len(unique), n_crit=len(crit),
            n_major=len(major), n_minor=len(minor), set_assessment=sv,
            findings="\n".join(line(f) for f in top[:80]) or "нет")
        valid = {f.id for f in unique}
        try:
            data = self.llm.complete_json(prompts.SYSTEM, prompt, tag="synthesis")
            fixes = []
            for fx in data.get("top_fixes") or []:
                if isinstance(fx, dict) and _str(fx.get("action")):
                    ids = []
                    for x in fx.get("finding_ids") or []:
                        m = re.search(r"D-?(\d+)", str(x), re.I)
                        if m and f"D-{int(m.group(1)):03d}" in valid:
                            ids.append(f"D-{int(m.group(1)):03d}")
                    fixes.append({"action": _str(fx.get("action"), 800), "finding_ids": list(dict.fromkeys(ids))})
            return Synthesis(dev, test, _str(data.get("summary"), 1500), _str(data.get("dev_rationale"), 1000),
                             _str(data.get("test_rationale"), 1000), fixes[:10], "llm")
        except LLMError as e:
            self.warnings.append(f"Итоговый вывод сформирован правилом (модель недоступна: {str(e)[:150]})")
            fixes = [{"action": f.recommendation or f.title, "finding_ids": [f.id]} for f in top[:8]]
            return Synthesis(dev, test,
                             f"Выделено требований: {len(reqs)}; уникальных замечаний: {len(unique)}, "
                             f"из них критичных: {len(crit)}.",
                             f"Критичных дефектов: {len(crit)}, существенных: {len(major)}.",
                             f"Критичных дефектов, мешающих проектированию тестов: "
                             f"{sum(f.criterion in TEST_BLOCKING for f in crit)}.", fixes, "rule")

    # ------------------------------------------------------------ coverage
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
