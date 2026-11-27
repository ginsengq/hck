"""Формирование отчёта (Markdown) и машиночитаемой выгрузки (JSON)."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime

from .criteria import (BY_CODE, INDIVIDUAL, INDIVIDUAL_CODES, NFR_BY_KEY, NFR_STATUS_RU, SET,
                       SEVERITY_ICON, SEVERITY_RU, TEST_BLOCKING)
from .clarify import PRIORITIES, PRIORITY_ICON, PRIORITY_RU, TOPIC_RU
from .heuristics import INJECTION_RULES, injection_lines
from .llm import LLMStats
from .loader import Document
from .pipeline import GROUNDED, KINDS_RU, Evidence, Finding, ReviewResult
from .scoring import FORMULA, BaselineDiff, score_document

GATE_ICON = {"PASS": "✅ [PASS]", "WARN": "⚠️ [WARN]", "FAIL": "❌ [FAIL]"}

VERDICT_ICON = {"Нет": "❌", "Условно": "⚠️", "Да": "✅"}
SEV_ORDER = {"critical": 0, "major": 1, "minor": 2}


@dataclass
class RunMeta:
    started: datetime
    finished: datetime
    model: str
    agent_version: str
    command: str
    input_display: str
    stats: LLMStats
    batch_size: int
    verify: bool
    routing: str = ""
    concurrency: int = 1
    effort: dict | None = None
    fast_models: list[str] | None = None
    baseline: BaselineDiff | None = None
    answers_file: str | None = None
    questions_file: str | None = None


# --------------------------------------------------------------------------- #
# Цитаты документа и ответы модели — недоверенный текст. В Markdown он не должен стать HTML
# (скрытый комментарий, <img onerror>, <script>) или опасной ссылкой (javascript:, data:).
# Свой HTML отчёт выводит только как якоря <a id="…"></a> — их пропускаем.
_ANCHOR = re.compile(r'^<a id="[a-z0-9-]+"></a>$')
_BAD_LINK = re.compile(r"\]\(\s*(javascript|vbscript|data|file):", re.I)


def _safe(line: str) -> str:
    if _ANCHOR.match(line):
        return line
    return _BAD_LINK.sub("](#", line.replace("<", "&lt;"))


def _cell(s: str | None) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def _trunc(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _title_line(title: str, description: str) -> str:
    """«**Заголовок.** Описание» без двойной точки и без повтора заголовка в описании."""
    t = (title or "").strip().rstrip(" .")
    d = (description or "").strip()
    if not t.endswith("…"):
        core = t.split(": ", 1)[-1].strip()
        if core and d.startswith(core):
            d = d[len(core):].lstrip(" .!?;:")
    end = "" if t.endswith(("…", "!", "?")) else "."
    return f"**{t}{end}** {d}".rstrip()


def _q(s: str, n: int = 300) -> str:
    return f"«{_trunc(s, n)}»"


def _r(rid: str) -> str:
    return f"[{rid}](#{rid.lower()})"


def _d(did: str) -> str:
    return f"[{did}](#{did.lower()})"


def _ranges(nums: list[int]) -> str:
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}–{nums[j]}")
        i = j + 1
    return ", ".join(out)


def _duration(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60} мин {sec % 60} с" if sec >= 60 else f"{sec} с"


def _num(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def _sev(f: Finding) -> str:
    return f"{SEVERITY_ICON[f.severity]} {SEVERITY_RU[f.severity]}"


def _crit(code: str, with_source: bool = False) -> str:
    c = BY_CODE[code]
    return f"{c.code} — {c.name}" + (f" ({c.source})" if with_source else "")


def _evidence(doc: Document, e: Evidence) -> str:
    if e.match == "none":
        where = "место не подтверждено" + (f" (модель указала {doc.ref(e.start, e.end)})" if e.start else "")
        return f"{where}: {_q(e.quote, 300)} — *цитата не найдена в документе дословно*"
    mark = " ≈" if e.match == "fuzzy" else ""
    return f"{doc.ref(e.start, e.end)}: {_q(e.quote, 300)}{mark}"


def _place(doc: Document, f: Finding) -> str:
    e = next((e for e in f.evidence if e.match != "none"), None)
    return doc.ref(e.start, e.end, section=False) if e else "—"


# --------------------------------------------------------------------------- #
class _Renderer:
    def __init__(self, doc: Document, res: ReviewResult, meta: RunMeta):
        self.doc, self.res, self.meta = doc, res, meta
        self.score = score_document(res)
        self.out: list[str] = []
        self.reqs = {r.id: r for r in res.requirements}
        self.q_of: dict[str, list[str]] = {}   # замечание → сводные вопросы агента уточнений
        for q in res.questions:
            for fid in q.finding_ids:
                self.q_of.setdefault(fid, []).append(q.id)
        self.counted = [f for f in res.findings if f.counted]
        self.unique = [f for f in res.findings if f.unique]
        self.by_req: dict[str, list[Finding]] = defaultdict(list)
        self.mentions: dict[str, list[Finding]] = defaultdict(list)
        for f in self.counted:
            if f.scope == "requirement":
                self.by_req[f.requirements[0]].append(f)
                for rid in f.requirements[1:]:
                    self.mentions[rid].append(f)
            else:
                for rid in f.requirements:
                    self.mentions[rid].append(f)

    def w(self, *lines: str) -> None:
        self.out.extend(_safe(x) for x in lines)

    # ------------------------------------------------------------------ main
    def render(self) -> str:
        s = self.res.synthesis
        crit = sum(f.severity == "critical" for f in self.unique)
        gate_ok = sum(g.status == "PASS" for g in self.res.gate)
        self.w("# Отчёт о проверке требований", "",
               f"> **Документ:** {self.doc.title} · **Оценка:** {self.score.label} · "
               f"**Требований:** {len(self.res.requirements)} · "
               f"**Уникальных нарушений:** {len(self.unique)} (критичных: {crit}) · "
               f"**Начинать разработку:** {VERDICT_ICON[s.dev]} {s.dev} · "
               f"**Тестирование:** {VERDICT_ICON[s.test]} {s.test} · "
               f"**Вопросов автору:** {len(self.res.questions)} "
               f"(блокируют разработку: {sum(q.priority == 'blocker' for q in self.res.questions)})"
               + (f" · **Контроль качества отчёта:** {gate_ok}/{len(self.res.gate)}" if self.res.gate else ""), "",
               "Отчёт сформирован агентом автоматически; ссылки «строка N» указывают на строки проверяемого "
               "документа, цитаты приведены дословно.", "")
        self.toc()
        self.passport()
        self.segmentation()
        self.per_requirement()
        self.set_level()
        self.summary()
        self.verdict()
        self.gate()
        self.appendices()
        return "\n".join(self.out).rstrip() + "\n"

    def toc(self) -> None:
        self.w("**Содержание:** [1. Паспорт прогона](#1-паспорт-прогона) · "
               "[2. Нарезка требований](#2-нарезка-требований) · "
               "[3. Проверка каждого требования](#3-проверка-каждого-требования) · "
               "[4. Проверка набора требований](#4-проверка-набора-требований) · "
               "[5. Сводка](#5-сводка) · [6. Итог](#6-итог) · [Вопросы автору](#уточняющие-вопросы-к-автору-требований) · "
               "[7. Контроль качества отчёта](#7-контроль-качества-отчёта) · [Приложения](#приложения)", "")

    # ------------------------------------------------------------- passport
    def passport(self) -> None:
        m, doc = self.meta, self.doc
        tz = m.started.strftime("%z")
        tz = f"UTC{tz[:3]}:{tz[3:]}" if tz else ""
        size = f"{doc.pages} стр., {doc.line_count} строк текста" if doc.pages else f"{doc.line_count} строк"
        st = m.stats
        seg = ("нарезка по разметке (без LLM) → проверка требований ∥ проверка набора"
               if self.res.segmentation == "rules" else "нарезка моделью ∥ проверка набора → проверка требований")
        stages = ("эвристики → {} (пакеты по {}, до {} параллельно) → {}контроль качества → итог").format(
            seg, m.batch_size, m.concurrency, "самопроверка замечаний → " if m.verify else "")
        used = ", ".join(f"`{k}` — {v}" for k, v in st.by_model.most_common()) or "—"
        llm_line = (f"{st.calls} (HTTP-запросов: {st.http_requests}; переключений на резервную модель: "
                    f"{st.fallbacks}; дублирующих запросов: {st.hedges}"
                    + (f"; из дискового кэша: {st.disk_cache_hits}" if st.disk_cache_hits else "") + ")")
        tokens = (f"вход {_num(st.input_tokens)} (из кэша провайдера {_num(st.cached_tokens)}), "
                  f"выход {_num(st.output_tokens)}, размышления {_num(st.thinking_tokens)}")
        self.w("## 1. Паспорт прогона", "",
               "| Параметр | Значение |", "| :--- | :--- |",
               f"| Документ | **{_cell(doc.title)}** |",
               f"| Файл | `{_cell(m.input_display)}` ({doc.fmt}, {size}) |",
               f"| SHA-256 файла | `{doc.sha256}` |",
               f"| Дата и время прогона | {m.started.strftime('%Y-%m-%d %H:%M:%S')} {tz} |",
               f"| Модель | {_cell(m.model)}; {_cell(m.routing)} |",
               f"| Ответы получены от | {_cell(used)} |")
        if st.replayed:
            self.w(f"| ⚠️ Воспроизведение | ответы модели ({st.replayed}) взяты из записи прогона — см. «Команда "
                   f"запуска»; сеть не использовалась, отчёт построен текущей версией агента |")
        fast = set(m.fast_models or [])
        analytic = [r for r in st.records if r.stage in ("check", "set", "verify", "repair") and r.ok]
        degraded = [r for r in analytic if r.model in fast]
        if degraded:
            self.w(f"| ⚠️ Качество | {len(degraded)} из {len(analytic)} аналитических запросов (проверка требований, "
                   f"набора, самопроверка) обслужены облегчёнными моделями из-за перегрузки или исчерпания квоты "
                   f"основных — оценка серьёзности может быть менее точной; рекомендуется повторный прогон |")
        inj = [s for s in self.res.signals if s.rule in INJECTION_RULES]
        if inj:
            self.w(f"| ⚠️ Безопасность ввода | В документе {len(inj)} фрагм. текста, обращённого к ИИ-модели, или "
                   f"скрытого текста (строки {_ranges(injection_lines(self.res.signals))}). Агент обработал их как "
                   f"данные и предупредил модель; см. [приложение А](#приложение-а-автоматические-сигналы-эвристики) |")
        if self.res.gate:
            ok = sum(g.status == "PASS" for g in self.res.gate)
            bad = ", ".join(f"{g.code} {g.status}" for g in self.res.gate if g.status != "PASS")
            self.w(f"| Контроль качества отчёта | {ok} из {len(self.res.gate)} проверок PASS"
                   + (f" ({bad})" if bad else "") + f"; итераций исправления: {self.res.repair_rounds} — "
                   f"см. [раздел 7](#7-контроль-качества-отчёта) |")
        if self.res.answers:
            self.w(f"| Уточнения автора | учтено ответов: {len(self.res.answers)} "
                   f"({', '.join(a.qid for a in self.res.answers[:20])}) из анкеты `{_cell(m.answers_file)}` — "
                   f"агент проверял документ вместе с этими решениями автора |")
        if m.baseline:
            self.w(f"| Базовый прогон | `{_cell(m.baseline.file)}` от {m.baseline.started[:19].replace('T', ' ')} — "
                   f"см. [динамику](#динамика-относительно-предыдущего-прогона) |")
        self.w(f"| Версия агента | {_cell(m.agent_version)} |",
               "| Критерии | ISO/IEC/IEEE 29148:2018 п. 5.2.5, 5.2.6 (язык — п. 5.2.7); IEEE Std 830-1998 п. 4.3 "
               "(расшифровка — [приложение Г](#приложение-г-критерии-проверки)) |",
               f"| Этапы | {stages} |",
               f"| Обращений к LLM | {llm_line} |",
               f"| Токены | {tokens} |",
               f"| Длительность | {_duration((m.finished - m.started).total_seconds())} "
               f"(профиль — [приложение Е](#приложение-е-профиль-прогона)) |",
               f"| Команда запуска | `{_cell(m.command)}` |")
        if self.res.warnings:
            self.w(f"| Предупреждения | {len(self.res.warnings)} — см. [приложение Д]"
                   f"(#приложение-д-предупреждения-прогона) |")
        self.w("")

    # --------------------------------------------------------- segmentation
    def segmentation(self) -> None:
        reqs = self.res.requirements
        with_id = sum(1 for r in reqs if r.doc_id)
        content = len([ln for ln in self.doc.lines if ln.text.strip() and not ln.is_heading])
        uncovered = len(self.res.uncovered)
        src = ("строкам исходного файла" if self.doc.fmt in ("Markdown", "Текст")
               else "строкам текста, извлечённого из файла (с номером страницы для PDF)")
        if self.res.segmentation == "rules":
            how = ("Нарезка выполнена детерминированно по разметке документа (пункты с ID, списки, строки таблиц, "
                   "примеры под заголовком) — без LLM, поэтому при повторном прогоне ID и границы требований "
                   "не меняются. Служебные разделы (паспорт, ревью, согласование) и вводный текст частей в нарезку "
                   "не входят, но учитываются при проверке набора. ")
        else:
            how = ("Нарезку выполнила модель: документ слабо структурирован для нарезки по разметке"
                   + (f" ({_cell(self.res.segmentation_note)})" if self.res.segmentation_note else "") + ". ")
        self.w("## 2. Нарезка требований", "", how +
               f"Агент выделил **{len(reqs)}** требований: {with_id} — с идентификатором из документа, "
               f"{len(reqs) - with_id} — без номера в документе (им присвоены идентификаторы R-…, "
               f"исходная цитата сохранена). Номера строк соответствуют {src}. "
               f"Строк документа вне нарезки (без заголовков, пустых строк и шапок таблиц): {uncovered} "
               f"из {content} — перечислены в [приложении Б](#приложение-б-строки-вне-нарезки).", "",
               "| ID в отчёте | ID в документе | Место в документе | Тип | Краткая формулировка | Цитата |",
               "| :--- | :--- | :--- | :--- | :--- | :--- |")
        for r in reqs:
            self.w(f"| {_r(r.id)} | {_cell(r.doc_id) or '— (нет)'} | {_cell(self.doc.ref(r.start, r.end))} | "
                   f"{KINDS_RU.get(r.kind, r.kind)} | {_cell(r.summary)} | {_cell(_q(r.quote, 160))} |")
        self.w("")

    # -------------------------------------------------------- per requirement
    def _mark(self, rid: str, code: str) -> str:
        rr = self.res.req_results.get(rid)
        if rr is None or not rr.checked:
            return "❔"
        fs = [f for f in self.by_req.get(rid, []) if f.criterion == code]
        if fs:
            worst = min(fs, key=lambda f: SEV_ORDER[f.severity])
            return SEVERITY_ICON[worst.severity]
        return "—" if code in rr.na else "✅"

    def per_requirement(self) -> None:
        self.w("## 3. Проверка каждого требования", "",
               "### 3.1. Матрица оценок", "",
               "Легенда: ✅ — соответствует; 🔴 критичный, 🟠 существенный, 🟡 незначительный дефект; "
               "— неприменимо; ❔ — не проверено. Коды критериев: "
               + "; ".join(f"**{c.code}** — {c.name}" for c in INDIVIDUAL) + ".", "",
               "| Треб. | " + " | ".join(INDIVIDUAL_CODES) + " | Дефектов |",
               "| :--- | " + " | ".join(":---:" for _ in INDIVIDUAL_CODES) + " | :---: |")
        for r in self.res.requirements:
            n = len(self.by_req.get(r.id, []))
            self.w(f"| {_r(r.id)} | " + " | ".join(self._mark(r.id, c) for c in INDIVIDUAL_CODES)
                   + f" | {n or '—'} |")
        self.w("", "### 3.2. Замечания по требованиям", "")
        for r in self.res.requirements:
            rr = self.res.req_results.get(r.id)
            head = f"{r.id} · {r.doc_id}" if r.doc_id else f"{r.id} · без номера в документе"
            self.w(f'<a id="{r.id.lower()}"></a>', "", f"#### {head} — {_trunc(r.summary, 90)}", "",
                   f"*{self.doc.ref(r.start, r.end)} · {KINDS_RU.get(r.kind, r.kind)}*", "",
                   f"> {_trunc(r.quote, 600)}", "")
            if rr is None or not rr.checked:
                self.w("❔ Требование не проверено (см. предупреждения прогона).", "")
                continue
            fs = sorted(self.by_req.get(r.id, []), key=lambda f: (SEV_ORDER[f.severity], f.id))
            if not fs:
                self.w("✅ Дефектов не выявлено.", "")
            for f in fs:
                self.finding(f)
            if rr.rewrite:
                self.w("**Предлагаемая формулировка:**", "", f"> {_trunc(rr.rewrite, 1500)}", "")
            others = [f for f in self.mentions.get(r.id, [])]
            if others:
                self.w("Требование упоминается также в замечаниях: "
                       + ", ".join(f"{_d(f.id)} ({_trunc(f.title, 60)})" for f in others) + ".", "")

    def finding(self, f: Finding, show_reqs: bool = False) -> None:
        dup = f" · дубликат {_d(f.duplicate_of)}" if f.duplicate_of else ""
        self.w(f'<a id="{f.id.lower()}"></a>',
               f"**{f.id}** · {_sev(f)} · **{_crit(f.criterion)}** ({BY_CODE[f.criterion].source}){dup}  ",
               _title_line(f.title, f.description), "")
        ev = f.evidence
        if len(ev) == 1:
            self.w(f"- **Где:** {_evidence(self.doc, ev[0])}")
        else:
            self.w("- **Где:**")
            for e in ev:
                self.w(f"  - {_evidence(self.doc, e)}")
        reqs = f.requirements if show_reqs else f.requirements[1:]
        if reqs:
            label = "Затронутые требования" if show_reqs else "Связанные требования"
            self.w(f"- **{label}:** " + ", ".join(_r(x) for x in reqs))
        if f.recommendation:
            self.w(f"- **Как исправить:** {f.recommendation}")
        qlinks = ", ".join(f"[{q}](#{q.lower()})" for q in self.q_of.get(f.id, []))
        if f.question:
            self.w(f"- **Вопрос автору:** {f.question}" + (f" → в сводном списке {qlinks}" if qlinks else ""))
        elif qlinks:
            self.w(f"- **Вопрос автору:** см. {qlinks}")
        if f.repaired:
            self.w(f"- **Контроль качества:** {f.repaired}")
        if f.status == "confirmed":
            self.w("- **Самопроверка:** подтверждено" + (f" — {f.verify_note}" if f.verify_note else ""))
        elif f.status == "unverified" and self.meta.verify:
            self.w("- **Самопроверка:** вердикт не получен")
        if f.original_severity and f.original_severity != f.severity:
            self.w(f"- **Серьёзность:** исходно «{SEVERITY_RU[f.original_severity]}», скорректирована "
                   f"({', '.join(f.severity_changed_by) or 'самопроверка'})")
        self.w("")

    # ------------------------------------------------------------------ set
    def set_level(self) -> None:
        icon = {"ok": "✅ Соответствует", "issue": "❌ Есть нарушения", "unknown": "❔ Не оценено"}
        self.w("## 4. Проверка набора требований", "",
               "Оценка документа целиком по характеристикам набора требований (ISO/IEC/IEEE 29148:2018 п. 5.2.6, "
               "IEEE Std 830-1998 п. 4.3).", "",
               "| Код | Критерий | Источник | Вердикт | Обоснование |", "| :--- | :--- | :--- | :--- | :--- |")
        for v in self.res.set_verdicts:
            c = BY_CODE[v.criterion]
            n = sum(1 for f in self.counted if f.scope == "set" and f.criterion == v.criterion)
            refs = f" (замечаний: {n})" if n else ""
            self.w(f"| {c.code} | {c.name} | {c.source} | {icon.get(v.status, v.status)}{refs} | {_cell(v.comment)} |")
        self.w("")
        self.nfr()
        set_fs = sorted([f for f in self.counted if f.scope == "set"], key=lambda f: (SEV_ORDER[f.severity], f.id))
        self.w("### Замечания к набору требований", "")
        if not set_fs:
            self.w("Замечаний уровня набора нет.", "")
        for f in set_fs:
            self.finding(f, show_reqs=True)

    def nfr(self) -> None:
        if not self.res.nfr_coverage:
            return
        cnt = Counter(c.status for c in self.res.nfr_coverage)
        self.w("### Покрытие нефункциональных требований", "",
               "Категории модели качества ISO/IEC 25010 плюс интерфейсы и соответствие нормам (IEEE 830 п. 5.3). "
               "Безопасность оценивается всегда. Пороги и нормы, которых нет в документе, агент не придумывает: "
               "их отсутствие отмечается как «Не описано». "
               f"Итого: покрыто {cnt['covered']}, частично {cnt['partial']}, не описано {cnt['missing']}, "
               f"неприменимо {cnt['na']}.", "",
               "| Категория | Источник | Статус | Где в документе | Чего не хватает |",
               "| :--- | :--- | :--- | :--- | :--- |")
        for c in self.res.nfr_coverage:
            cat = NFR_BY_KEY[c.category]
            where = "; ".join(self.doc.ref(e.start, e.end, section=False) for e in c.evidence if e.match in GROUNDED)
            self.w(f"| {cat.name} | {cat.source} | {NFR_STATUS_RU.get(c.status, c.status)} | {where or '—'} | "
                   f"{_cell(c.comment)} |")
        self.w("")

    def doc_score(self) -> None:
        sc = self.score
        self.w("### Оценка документа", "",
               f"**{sc.label}** — средний балл требований {sc.requirements_avg:g}, штраф за замечания к набору "
               f"{sc.set_penalty}. Оценка считается детерминированно из подтверждённых нарушений ({FORMULA}).", "",
               "| Раздел | Требований | С дефектами | 🔴 | 🟠 | 🟡 | Оценка |",
               "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for s in sorted(self.score.sections, key=lambda s: s.score):
            self.w(f"| {_cell(s.name)} | {s.requirements} | {s.with_defects} | {s.severities['critical'] or ''} | "
                   f"{s.severities['major'] or ''} | {s.severities['minor'] or ''} | **{s.grade}** ({s.score}/100) |")
        self.w("")

    def dynamics(self) -> None:
        b = self.meta.baseline
        if not b:
            return
        sev = {k: SEVERITY_ICON.get(k, "") for k in SEVERITY_ICON}
        self.w("### Динамика относительно предыдущего прогона", "",
               f"Базовый прогон: `{_cell(b.file)}` от {b.started[:19].replace('T', ' ')}"
               + (f", оценка тогда — {b.score_before}, сейчас — {self.score.label}" if b.score_before else "")
               + ". Замечания сопоставлены по критерию, цитатам и сути, без номеров строк: после правок они сдвигаются.",
               "")
        if b.same_document:
            if self.res.answers:
                self.w(f"> Документ не менялся (тот же SHA-256): различия отражают учтённые ответы автора "
                       f"({len(self.res.answers)}) и разброс модели, а не правки текста.", "")
            else:
                self.w("> Документ не менялся (тот же SHA-256): различия отражают разброс модели, а не правки "
                       "текста.", "")
        self.w("| Изменение | Количество |", "| :--- | ---: |",
               f"| ✅ Устранено (было в прошлом прогоне, сейчас не найдено) | {len(b.fixed)} |",
               f"| ⏳ Осталось | {len(b.remaining)} |",
               f"| 🆕 Новые замечания | {len(b.new)} |", "")
        if b.fixed:
            self.w("**Устранено:**", "")
            for x in b.fixed[:40]:
                self.w(f"- {x['id']} {sev.get(x.get('severity'), '')} {x.get('criterion', '')} — {_cell(x.get('title'))}")
            self.w("")
        if b.new:
            self.w("**Новые:** " + ", ".join(_d(x) for x in b.new[:60]), "")

    # -------------------------------------------------------------- summary
    def summary(self) -> None:
        reqs = self.res.requirements
        rr = self.res.req_results
        n_unchecked = sum(1 for r in reqs if not (rr.get(r.id) and rr[r.id].checked))
        n_def = sum(1 for r in reqs if self.by_req.get(r.id))
        sev = Counter(f.severity for f in self.unique)
        dups = sum(1 for f in self.counted if f.duplicate_of)
        rejected = sum(1 for f in self.res.findings if f.status == "rejected")
        n_set = sum(1 for f in self.counted if f.scope == "set")
        self.w("## 5. Сводка", "",
               "| Показатель | Значение |", "| :--- | :--- |",
               f"| Требований выделено | {len(reqs)} |",
               f"| Требований с дефектами | {n_def} |",
               f"| Требований без дефектов | {len(reqs) - n_def - n_unchecked} |")
        if n_unchecked:
            self.w(f"| Не проверено (ошибки модели) | {n_unchecked} |")
        self.w(f"| Нарушений всего | {len(self.counted)} (к отдельным требованиям: {len(self.counted) - n_set}, "
               f"к набору: {n_set}) |",
               f"| Уникальных нарушений (без дубликатов) | {len(self.unique)} — 🔴 критичных: {sev['critical']}, "
               f"🟠 существенных: {sev['major']}, 🟡 незначительных: {sev['minor']} |",
               f"| Дубликатов (тот же дефект у другого требования) | {dups} |",
               f"| Отклонено самопроверкой и контролем качества | "
               f"{rejected if self.meta.verify else 'самопроверка отключена'} |",
               f"| Сигналов эвристик | {len(self.res.signals)} |", "")
        self.doc_score()
        self.dynamics()

        self.w("### Нарушения по критериям", "",
               "| Критерий | Источник | Всего | 🔴 | 🟠 | 🟡 |", "| :--- | :--- | :---: | :---: | :---: | :---: |")
        by_c: dict[str, Counter] = defaultdict(Counter)
        for f in self.unique:
            by_c[f.criterion][f.severity] += 1
        for c in INDIVIDUAL + SET:
            cnt = by_c.get(c.code)
            if cnt:
                self.w(f"| {c.code} — {c.name} | {c.source} | {sum(cnt.values())} | {cnt['critical'] or ''} | "
                       f"{cnt['major'] or ''} | {cnt['minor'] or ''} |")
        self.w("")

        crit = sorted([f for f in self.unique if f.severity == "critical"],
                      key=lambda f: (f.criterion not in TEST_BLOCKING, f.id))
        self.w("### Критичные дефекты", "")
        if not crit:
            self.w("Критичных дефектов не выявлено.", "")
            return
        self.w("Непроверяемые, противоречивые, неполные и иные формулировки, блокирующие разработку или "
               "тестирование:", "",
               "| ID | Требования | Тип дефекта | Место | Суть |", "| :--- | :--- | :--- | :--- | :--- |")
        for f in crit:
            reqs_s = ", ".join(_r(x) for x in f.requirements) or "набор"
            self.w(f"| {_d(f.id)} | {reqs_s} | {BY_CODE[f.criterion].defect} ({f.criterion}) | "
                   f"{_cell(_place(self.doc, f))} | {_cell(f.title)} |")
        self.w("")

    # -------------------------------------------------------------- verdict
    def verdict(self) -> None:
        s = self.res.synthesis
        self.w("## 6. Итог", "",
               "| Вопрос | Ответ | Обоснование |", "| :--- | :--- | :--- |",
               f"| Можно ли начинать разработку? | {VERDICT_ICON[s.dev]} **{s.dev}** | {_cell(s.dev_rationale)} |",
               f"| Можно ли начинать тестирование (проектирование тестов)? | {VERDICT_ICON[s.test]} **{s.test}** | "
               f"{_cell(s.test_rationale)} |", "",
               "*Правило вердикта: есть подтверждённые критичные дефекты — «Нет»; только существенные — "
               "«Условно» (старт с явными допущениями); иначе — «Да». Для тестирования учитываются дефекты "
               "проверяемости, однозначности, полноты, корректности и непротиворечивости.*", "")
        if s.summary:
            self.w(s.summary, "")
        self.w("### Что исправить в первую очередь", "")
        if not s.top_fixes:
            self.w("Исправлений не требуется.", "")
        for i, fx in enumerate(s.top_fixes, 1):
            ids = fx.get("finding_ids") or []
            self.w(f"{i}. {fx['action']}" + (f" — закрывает {', '.join(_d(x) for x in ids)}" if ids else ""))
        self.w("")
        self.questions()

    def questions(self) -> None:
        qs = self.res.questions
        self.w("### Уточняющие вопросы к автору требований", "")
        if self.res.answers:
            self.w("Учтены ответы автора: " + "; ".join(f"**{a.qid}** — {_cell(a.answer[:160])}"
                                                      for a in self.res.answers[:15]) + ".", "")
        if not qs:
            self.w("Открытых вопросов нет.", "")
            return
        by_p = Counter(q.priority for q in qs)
        agent = sum(q.source == "agent" for q in qs)
        self.w(f"Агент уточнений свёл замечания в **{len(qs)}** вопросов: один вопрос — одно решение, которое "
               f"может принять только автор требований. Блокируют разработку: {by_p['blocker']}, блокируют "
               f"проектирование тестов: {by_p['test']}, уточнения: {by_p['clarify']}. У вопроса есть варианты "
               f"ответа и предложение агента на случай, если автор согласится с ним."
               + (f" Вопросов из черновиков замечаний: {len(qs) - agent}." if agent < len(qs) else ""), "")
        if self.meta.questions_file:
            self.w(f"Анкета для автора — `{_cell(self.meta.questions_file)}`: впишите ответы и запустите проверку "
                   f"повторно с `--answers`, агент учтёт решения и покажет, какие дефекты закрыты.", "")
        for prio in PRIORITIES:
            group = [q for q in qs if q.priority == prio]
            if not group:
                continue
            self.w(f"#### {PRIORITY_ICON[prio]} {PRIORITY_RU[prio].capitalize()}", "")
            for q in group:
                self.w(f'<a id="{q.id.lower()}"></a>', f"**{q.id}.** {q.question} *({TOPIC_RU[q.topic]})*", "")
                if q.options:
                    self.w("- Варианты: " + "; ".join(f"{chr(0x410 + i)}) {_cell(o)}" for i, o in enumerate(q.options)))
                if q.default:
                    self.w(f"- Предложение агента: {_cell(q.default)}")
                if q.why:
                    self.w(f"- Без ответа: {_cell(q.why)}")
                links = [_d(x) for x in q.finding_ids] + [_r(x) for x in q.requirement_ids]
                if links:
                    self.w(f"- Закрывает: {', '.join(links)}")
                self.w("")

    # --------------------------------------------------------- quality gate
    def gate(self) -> None:
        if not self.res.gate:
            return
        ok = sum(g.status == "PASS" for g in self.res.gate)
        self.w("## 7. Контроль качества отчёта", "",
               "Детерминированные проверки отчёта по требованиям ТЗ и контрактам агента. Перед выпуском агент "
               "вернул модели замечания без найденной цитаты и требования без исправленной формулировки "
               f"(итераций исправления: {self.res.repair_rounds}); что не исправилось — отмечено ниже. "
               f"Итого: {ok} из {len(self.res.gate)} PASS.", "",
               "| № | Проверка | Результат | Детали |", "| :--- | :--- | :--- | :--- |")
        for g in self.res.gate:
            self.w(f"| {g.code} | {g.title} | {GATE_ICON.get(g.status, g.status)} | {_cell(g.detail)} |")
        self.w("")

    # ------------------------------------------------------------ appendices
    def appendices(self) -> None:
        doc = self.doc
        self.w("## Приложения", "", "### Приложение А. Автоматические сигналы (эвристики)", "",
               "Детерминированная проверка без LLM по словарям ISO/IEC/IEEE 29148:2018 п. 5.2.7. Сигналы — "
               "подсказки для модели, а не нарушения: в нарушения попадает только то, что подтвердила проверка.", "")
        groups: dict[tuple[str, str, str], list] = defaultdict(list)
        for sgl in self.res.signals:
            groups[(sgl.rule, sgl.message, sgl.criterion)].append(sgl)
        if not groups:
            self.w("Сигналов нет.", "")
        else:
            self.w("| Сигнал | Критерий | Строки | Найдено |", "| :--- | :--- | :--- | :--- |")
            for (rule, msg, crit), items in groups.items():
                lines = [n for s_ in items for n in range(s_.start, s_.end + 1)] \
                    if rule != "id_gap" else [s_.start for s_ in items]
                found = list(dict.fromkeys(m for s_ in items for m in s_.matches))
                self.w(f"| {msg} | {crit} | {_ranges(lines)} | {_cell(', '.join(found[:10]))}"
                       f"{' …' if len(found) > 10 else ''} |")
            self.w("")

        self.w("### Приложение Б. Строки вне нарезки", "")
        if not self.res.uncovered:
            self.w("Все содержательные строки документа вошли в выделенные требования.", "")
        else:
            self.w("Содержательные строки, не вошедшие ни в одно требование (служебные поля, шаблонные разделы и т. п.). "
                   "Их незаполненность и полнота оцениваются на уровне набора.", "")
            for no in self.res.uncovered[:80]:
                self.w(f"- {doc.ref(no)}: {_q(doc.line(no).text, 140)}")
            if len(self.res.uncovered) > 80:
                self.w(f"- … и ещё {len(self.res.uncovered) - 80}")
            self.w("")

        self.w("### Приложение В. Замечания, отклонённые самопроверкой", "")
        rej = [f for f in self.res.findings if f.status == "rejected"]
        if not self.meta.verify:
            self.w("Самопроверка отключена (--no-verify).", "")
        elif not rej:
            self.w("Отклонённых замечаний нет.", "")
        else:
            self.w("Показаны для прозрачности; в подсчёты не входят.", "",
                   "| ID | Требования | Критерий | Замечание | Причина отклонения |", "| :--- | :--- | :--- | :--- | :--- |")
            for f in rej:
                self.w(f"| {f.id} | {', '.join(f.requirements) or 'набор'} | {f.criterion} | {_cell(f.title)} | "
                       f"{_cell(f.verify_note)} |")
            self.w("")

        self.w("### Приложение Г. Критерии проверки", "",
               "| Код | Уровень | Критерий | Источник | Что проверяется |", "| :--- | :--- | :--- | :--- | :--- |")
        for c in INDIVIDUAL:
            self.w(f"| {c.code} | требование | {c.name} | {c.source} | {_cell(c.check)} |")
        for c in SET:
            self.w(f"| {c.code} | набор | {c.name} | {c.source} | {_cell(c.check)} |")
        self.w("", "Серьёзность: 🔴 критично — блокирует разработку или тестирование; 🟠 существенно — нужны "
               "уточнения, возможен старт с допущением; 🟡 незначительно — оформление и стиль.", "")

        self.w("### Приложение Д. Предупреждения прогона", "")
        if not self.res.warnings:
            self.w("Предупреждений нет.", "")
        for wmsg in self.res.warnings:
            self.w(f"- {wmsg}")
        if self.res.warnings:
            self.w("")
        self.profile()

    def profile(self) -> None:
        st = self.meta.stats
        total = (self.meta.finished - self.meta.started).total_seconds()
        self.w("### Приложение Е. Профиль прогона", "",
               "Этапы идут параллельно, где это позволяют зависимости: проверка набора стартует сразу, "
               "одновременно с нарезкой и проверкой требований; пакеты требований и кластеры самопроверки "
               "обрабатываются параллельно. Время — от начала прогона.", "",
               "| Этап | Начало, с | Конец, с | Длительность, с | Вызовов LLM | Сумма времени вызовов, с |",
               "| :--- | ---: | ---: | ---: | ---: | ---: |")
        from .pipeline import STAGE_RU
        for t in self.res.timings:
            recs = [r for r in st.records if r.stage == t.stage]
            self.w(f"| {STAGE_RU.get(t.stage, t.stage)} | {t.start:.1f} | {t.end:.1f} | {t.end - t.start:.1f} | "
                   f"{len(recs) or '—'} | {sum(r.seconds for r in recs):.1f} |")
        busy = sum(r.seconds for r in st.records)
        if total > 0 and busy:
            self.w("", f"Суммарное время вызовов LLM — {busy:.0f} с при длительности прогона {total:.0f} с: "
                       f"параллелизм сократил время ожидания в {busy / total:.1f} раза.")
        self.w("", "| Вызов | Модель | Старт, с | Время, с | Вход | Из кэша | Выход | Размышления | Попыток |",
               "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        t0 = self.res.started_at
        for r in sorted(st.records, key=lambda r: r.started):
            model = f"`{r.model}`" if r.model else "—"
            note = " (кэш)" if r.disk_cache else (f" (+{r.hedged} дубль)" if r.hedged else "")
            self.w(f"| {r.tag}{note} | {model} | {r.started - t0:.1f} | {r.seconds:.1f} | {_num(r.input_tokens)} | "
                   f"{_num(r.cached_tokens)} | {_num(r.output_tokens)} | {_num(r.thinking_tokens)} | {r.attempts} |")
        self.w("")


def render_markdown(doc: Document, res: ReviewResult, meta: RunMeta) -> str:
    return _Renderer(doc, res, meta).render()


def to_json(doc: Document, res: ReviewResult, meta: RunMeta) -> str:
    findings = []
    for f in res.findings:
        d = asdict(f)
        d.update(counted=f.counted, unique=f.unique,
                 locations=[doc.ref(e.start, e.end) if e.start else None for e in f.evidence])
        findings.append(d)
    st = meta.stats
    llm = {k: v for k, v in vars(st).items() if k not in ("records", "by_model")}
    llm["by_model"] = dict(st.by_model)
    payload = {
        "passport": {
            "document_title": doc.title, "file": meta.input_display, "format": doc.fmt, "sha256": doc.sha256,
            "lines": doc.line_count, "pages": doc.pages, "started": meta.started.isoformat(),
            "finished": meta.finished.isoformat(),
            "duration_s": round((meta.finished - meta.started).total_seconds(), 1), "model": meta.model,
            "routing": meta.routing, "agent_version": meta.agent_version, "command": meta.command, "llm": llm,
            "batch_size": meta.batch_size, "concurrency": meta.concurrency, "effort": meta.effort,
            "self_verification": meta.verify, "segmentation": res.segmentation,
            "segmentation_note": res.segmentation_note,
        },
        "profile": {
            "stages": [asdict(t) for t in res.timings],
            "calls": [dict(asdict(r), started=round(r.started - res.started_at, 2)) for r in st.records],
        },
        "requirements": [dict(asdict(r), location=doc.ref(r.start, r.end)) for r in res.requirements],
        "requirement_results": {k: asdict(v) for k, v in res.req_results.items()},
        "findings": findings,
        "set_assessment": [asdict(v) for v in res.set_verdicts],
        "nfr_coverage": [asdict(c) for c in res.nfr_coverage],
        "assessment_score": asdict(score_document(res)),
        "verdict": asdict(res.synthesis),
        "questions": [asdict(q) for q in res.questions],
        "answers": [asdict(a) for a in res.answers],
        "quality_gate": {"checks": [asdict(g) for g in res.gate], "repair_rounds": res.repair_rounds},
        "baseline_comparison": asdict(meta.baseline) if meta.baseline else None,
        "heuristic_signals": [asdict(s) for s in res.signals],
        "uncovered_lines": res.uncovered,
        "warnings": res.warnings,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
