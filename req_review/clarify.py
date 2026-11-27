"""Агент уточнений: вопросы к автору требований и цикл «вопросы → ответы → перепроверка».

Роль в конвейере — аналитик-интервьюер. После самопроверки и контроля качества он видит
документ и подтверждённые нарушения и составляет сводный список вопросов:

* один вопрос — одно решение, которое может принять только автор (бизнес-правило,
  граница, поведение при сбое, контракт API), а не правка оформления;
* приоритет: блокирует разработку / блокирует проектирование тестов / уточнение;
* варианты ответа, предложение агента по умолчанию с обоснованием и последствие без ответа;
* связь с замечаниями (D-…) и требованиями (R-…).

Модель предлагает вопросы, а код здесь делает детерминированную часть: проверяет ID,
склеивает дубли, поднимает приоритет вопросов по критичным дефектам, добавляет вопросы
по критичным дефектам, которые модель не покрыла, сортирует и нумерует Q-01…

Анкета ``*.questions.md`` уходит автору; заполненную анкету агент принимает флагом
``--answers`` и учитывает ответы как уточнения к документу при повторной проверке.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

PRIORITIES = ("blocker", "test", "clarify")
PRIORITY_RU = {"blocker": "блокирует разработку", "test": "блокирует проектирование тестов",
               "clarify": "уточнение"}
PRIORITY_ICON = {"blocker": "🔴", "test": "🟠", "clarify": "🟡"}
TOPICS = ("business_rules", "api", "data", "nfr", "security", "process", "ui", "document")
TOPIC_RU = {"business_rules": "Бизнес-правила", "api": "API", "data": "Данные", "nfr": "НФТ",
            "security": "Безопасность", "process": "Процесс", "ui": "UI", "document": "Документ"}
MAX_QUESTIONS = 15
DEFAULT_WORDS = {"по умолчанию", "default", "+", "да", "принять", "согласен", "согласна", "ок", "ok"}


@dataclass
class Question:
    id: str
    priority: str
    topic: str
    question: str
    options: list[str] = field(default_factory=list)
    default: str = ""
    why: str = ""
    finding_ids: list[str] = field(default_factory=list)
    requirement_ids: list[str] = field(default_factory=list)
    source: str = "agent"   # agent — агент уточнений; finding — черновик вопроса из замечания


@dataclass
class Answer:
    qid: str
    question: str
    answer: str


def _clean(v, limit: int = 600) -> str:
    return re.sub(r"\s+", " ", str(v or "")).strip()[:limit]


def _similar(a: str, b: str) -> bool:
    na, nb = re.sub(r"\W+", " ", a.lower()).strip(), re.sub(r"\W+", " ", b.lower()).strip()
    return na == nb or SequenceMatcher(None, na, nb).ratio() >= 0.82


def build(raw: dict | None, findings: list, req_ids: set[str]) -> list[Question]:
    """Ответ модели → проверенный, склеенный, упорядоченный список вопросов.

    findings — подтверждённые уникальные замечания (объекты с id, severity, requirements, question).
    """
    by_id = {f.id: f for f in findings}
    sev_rank = {"critical": 0, "major": 1, "minor": 2}
    out: list[Question] = []
    for it in (raw or {}).get("questions") or []:
        if not isinstance(it, dict):
            continue
        text = _clean(it.get("question"), 400)
        if len(text) < 10:
            continue
        fids = [f"D-{int(m):03d}" for m in re.findall(r"D-?(\d+)", " ".join(map(str, it.get("finding_ids") or [])))]
        fids = [x for x in dict.fromkeys(fids) if x in by_id]
        rids = [f"R-{m}" for m in re.findall(r"R-?(\d+)", " ".join(map(str, it.get("requirement_ids") or [])))]
        rids = [x for x in dict.fromkeys(_norm_rid(r, req_ids) for r in rids) if x]
        for fid in fids:  # требования берём и из связанных замечаний
            rids += [r for r in by_id[fid].requirements if r not in rids]
        prio = str(it.get("priority", "")).strip().lower()
        prio = prio if prio in PRIORITIES else "clarify"
        if any(by_id[x].severity == "critical" for x in fids) and prio == "clarify":
            prio = "test"  # ответ закрывает критичный дефект — это не «просто уточнение»
        topic = str(it.get("topic", "")).strip().lower()
        q = Question("", prio, topic if topic in TOPICS else "document", text,
                     [o for o in (_clean(x, 200) for x in it.get("options") or []) if o][:4],
                     _clean(it.get("default"), 400), _clean(it.get("why"), 300), fids, rids[:6])
        dup = next((p for p in out if _similar(p.question, q.question)
                    or (q.finding_ids and set(q.finding_ids) == set(p.finding_ids))), None)
        if dup:
            dup.finding_ids += [x for x in q.finding_ids if x not in dup.finding_ids]
            dup.requirement_ids += [x for x in q.requirement_ids if x not in dup.requirement_ids][:6]
            dup.priority = min(dup.priority, q.priority, key=PRIORITIES.index)
            continue
        out.append(q)
    # критичные дефекты, решение по которым зависит от автора, обязаны быть покрыты вопросом
    covered = {x for q in out for x in q.finding_ids}
    for f in sorted(findings, key=lambda f: (sev_rank.get(f.severity, 3), f.id)):
        if f.severity != "critical" or f.id in covered or not getattr(f, "question", None):
            continue
        if any(_similar(q.question, f.question) for q in out):
            continue
        out.append(Question("", "blocker", "document", _clean(f.question, 400), [], "",
                            _clean(f.title, 300), [f.id], list(f.requirements[:6]), "finding"))

    def key(q: Question):
        sev = min((sev_rank.get(by_id[x].severity, 3) for x in q.finding_ids), default=3)
        first = min((_rnum(r) for r in q.requirement_ids), default=10 ** 6)
        return PRIORITIES.index(q.priority), sev, first

    out.sort(key=key)
    out = out[:MAX_QUESTIONS + 5]
    for i, q in enumerate(out, 1):
        q.id = f"Q-{i:02d}"
    return out


def from_findings(findings: list) -> list[Question]:
    """Запасной путь без модели: черновики вопросов из замечаний, без дублей."""
    drafts = [f for f in findings if getattr(f, "question", None) and f.severity in ("critical", "major")]
    raw = {"questions": [{"question": f.question, "priority": "blocker" if f.severity == "critical" else "test",
                          "finding_ids": [f.id], "why": f.title} for f in drafts]}
    qs = build(raw, findings, set())
    for q in qs:
        q.source = "finding"
    return qs


def _rnum(rid: str) -> int:
    m = re.search(r"(\d+)", rid)
    return int(m.group(1)) if m else 10 ** 6


def _norm_rid(rid: str, req_ids: set[str]) -> str | None:
    n = _rnum(rid)
    for cand in (f"R-{n:02d}", f"R-{n:03d}", f"R-{n}"):
        if cand in req_ids:
            return cand
    return None


# --------------------------------------------------------------------------- #
# анкета для автора и разбор ответов
# --------------------------------------------------------------------------- #
def questionnaire(title: str, questions: list[Question], rerun_cmd: str) -> str:
    lines = [f"# Вопросы к автору требований — «{title}»", "",
             "Анкету сформировал агент проверки требований. Впишите решение после «Ответ:» (можно в несколько "
             "строк). Чтобы принять предложение агента, напишите «по умолчанию». Вопросы без ответа "
             "останутся открытыми.", "",
             "Повторная проверка с учётом ответов:", "", "```bash", rerun_cmd, "```", ""]
    for q in questions:
        lines += [f"## {q.id} · {PRIORITY_ICON[q.priority]} {PRIORITY_RU[q.priority]} · {TOPIC_RU[q.topic]}", "",
                  f"Вопрос: {q.question}"]
        if q.options:
            lines.append("Варианты: " + "; ".join(f"{chr(0x410 + i)}) {o}" for i, o in enumerate(q.options)))
        if q.default:
            lines.append(f"Предложение агента: {q.default}")
        if q.why:
            lines.append(f"Зачем: {q.why}")
        links = ", ".join(q.finding_ids + q.requirement_ids)
        if links:
            lines.append(f"Связано: {links}")
        lines += ["Ответ: ", ""]
    # текст вопросов пишет модель: как и в отчёте, он не должен стать HTML в просмотрщике Markdown
    text = "\n".join(lines).replace("<", "&lt;")
    return text.rstrip("\n") + "\n"  # пробел после последнего «Ответ:» сохраняем


def load_answers(path: str | Path) -> list[Answer]:
    """Разбирает заполненную анкету. Пустые ответы пропускает; «по умолчанию» = предложение агента."""
    text = Path(path).read_text(encoding="utf-8-sig")
    out: list[Answer] = []
    for block in re.split(r"^##\s+", text, flags=re.M)[1:]:
        m = re.match(r"(Q-\d+)", block)
        if not m:
            continue
        q = re.search(r"^Вопрос:\s*(.+)$", block, re.M)
        d = re.search(r"^Предложение агента:\s*(.+)$", block, re.M)
        a = re.search(r"^Ответ:[ \t]*(.*)\Z", block, re.M | re.S)
        ans = _clean(a.group(1) if a else "", 2000)
        if not ans:
            continue
        if ans.lower().strip(" .!") in DEFAULT_WORDS:
            if not d:
                continue
            ans = f"принято предложение агента: {_clean(d.group(1), 600)}"
        out.append(Answer(m.group(1), _clean(q.group(1) if q else "", 400), ans))
    return out
