"""Оценка документа числом и буквой и сравнение с предыдущим прогоном.

Оценка детерминированная и считается только из подтверждённых нарушений:

* балл требования = 100 − 40 за критичное (не больше одного) − 15 за каждое существенное
  (не больше двух) − 5 за каждое незначительное (не больше двух), но не меньше 0;
* балл раздела = средний балл его требований;
* балл документа = средний балл требований − штраф за замечания к набору
  (10 за критичное, 5 за существенное, 2 за незначительное, суммарно не больше 40);
* критичный дефект ограничивает оценку сверху: раздел или документ с критичным дефектом получает
  не больше 69 (D) — средний балл не должен прятать блокер разработки;
* буква: A ≥ 90, B ≥ 80, C ≥ 70, D ≥ 60, иначе F.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .loader import normalize

REQ_PENALTY = {"critical": 40, "major": 15, "minor": 5}
REQ_CAP = {"critical": 1, "major": 2, "minor": 2}
SET_PENALTY = {"critical": 10, "major": 5, "minor": 2}
SET_PENALTY_CAP = 40
CRITICAL_CEILING = 69  # с критичным дефектом — не выше D
FORMULA = ("балл требования = 100 − 40 за критичное (максимум одно) − 15 за каждое существенное (максимум два) − "
           "5 за каждое незначительное (максимум два); балл раздела — средний балл его требований; балл документа — "
           "средний балл требований минус штраф за замечания к набору (10/5/2, не больше 40); раздел или документ "
           "с критичным дефектом — не выше 69; A ≥ 90, B ≥ 80, C ≥ 70, D ≥ 60, иначе F")


def grade(score: float) -> str:
    for threshold, letter in ((90, "A"), (80, "B"), (70, "C"), (60, "D")):
        if score >= threshold:
            return letter
    return "F"


@dataclass
class SectionScore:
    name: str
    requirements: int
    with_defects: int
    severities: dict
    score: int
    grade: str


@dataclass
class DocScore:
    score: int
    grade: str
    requirements_avg: float
    set_penalty: int
    sections: list[SectionScore] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.grade} ({self.score}/100)"


def requirement_score(severities: list[str]) -> int:
    c = Counter(severities)
    return max(0, 100 - sum(REQ_PENALTY[s] * min(c[s], REQ_CAP[s]) for s in REQ_PENALTY))


def _section_groups(reqs) -> dict[str, list]:
    """Группировка по самому верхнему уровню заголовков, на котором требований больше одной группы."""
    paths = [r.section.split(" › ") if r.section else [] for r in reqs]
    depth = max((len(p) for p in paths), default=0)
    for d in range(1, depth + 1):
        keys = {" › ".join(p[:d]) for p in paths}
        if len(keys) >= 2:
            groups: dict[str, list] = {}
            for r, p in zip(reqs, paths):
                groups.setdefault(p[d - 1] if len(p) >= d else "Без раздела", []).append(r)
            return groups
    return {"Документ": list(reqs)}


def score_document(res) -> DocScore:
    by_req: dict[str, list[str]] = defaultdict(list)
    for f in res.findings:
        if f.counted and f.scope == "requirement":
            by_req[f.requirements[0]].append(f.severity)
    checked = [r for r in res.requirements if (rr := res.req_results.get(r.id)) and rr.checked]
    scores = {r.id: requirement_score(by_req[r.id]) for r in checked}
    avg = sum(scores.values()) / len(scores) if scores else 0.0
    set_pen = min(SET_PENALTY_CAP, sum(SET_PENALTY[f.severity] for f in res.findings
                                       if f.unique and f.scope == "set"))
    total = max(0, round(avg - set_pen))
    if any(f.unique and f.severity == "critical" for f in res.findings):
        total = min(total, CRITICAL_CEILING)
    sections = []
    for name, reqs in _section_groups(checked).items():
        vals = [scores[r.id] for r in reqs]
        sev = Counter(s for r in reqs for s in by_req[r.id])
        s = round(sum(vals) / len(vals)) if vals else 0
        if sev.get("critical"):
            s = min(s, CRITICAL_CEILING)
        sections.append(SectionScore(name, len(reqs), sum(1 for r in reqs if by_req[r.id]),
                                     {k: sev.get(k, 0) for k in ("critical", "major", "minor")}, s, grade(s)))
    return DocScore(total, grade(total), round(avg, 1), set_pen, sections)


# --------------------------------------------------------------------------- #
# Сравнение с предыдущим прогоном (--baseline)
# --------------------------------------------------------------------------- #
MATCH_THRESHOLD = 0.55


@dataclass
class BaselineDiff:
    file: str
    started: str
    same_document: bool
    score_before: str | None
    fixed: list[dict]       # было и больше не находится
    remaining: list[dict]   # было и осталось: {before, now, title}
    new: list[str]          # ID новых замечаний текущего прогона


def _sim(a: str, b: str) -> float:
    a, b = normalize(a), normalize(b)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def compare(res, doc_sha256: str, prev: dict, prev_file: str) -> BaselineDiff:
    """Сопоставляет уникальные замечания текущего и предыдущего прогона: критерий, цитаты и суть.
    Номера строк не используются — после правок документа они сдвигаются."""
    before = [f for f in prev.get("findings", []) if f.get("unique", f.get("status") != "rejected"
                                                             and not f.get("duplicate_of"))]
    now = [f for f in res.findings if f.unique]
    pairs = []
    for i, p in enumerate(before):
        p_ev = " ".join(e.get("quote", "") for e in p.get("evidence", []))
        for j, c in enumerate(now):
            c_ev = " ".join(e.quote for e in c.evidence)
            score = (0.45 * _sim(p_ev, c_ev) + 0.35 * _sim(p.get("title", ""), c.title)
                     + 0.2 * (p.get("criterion") == c.criterion))
            if score >= MATCH_THRESHOLD:
                pairs.append((score, i, j))
    used_p, used_c, remaining = set(), set(), []
    for _score, i, j in sorted(pairs, reverse=True):
        if i in used_p or j in used_c:
            continue
        used_p.add(i)
        used_c.add(j)
        remaining.append({"before": before[i]["id"], "now": now[j].id, "title": now[j].title,
                          "severity_before": before[i].get("severity"), "severity_now": now[j].severity})
    fixed = [{"id": p["id"], "severity": p.get("severity"), "criterion": p.get("criterion"), "title": p.get("title")}
             for i, p in enumerate(before) if i not in used_p]
    new = [c.id for j, c in enumerate(now) if j not in used_c]
    passport = prev.get("passport", {})
    sc = prev.get("assessment_score") or {}
    return BaselineDiff(file=prev_file, started=passport.get("started", "?"),
                        same_document=passport.get("sha256") == doc_sha256,
                        score_before=f"{sc['grade']} ({sc['score']}/100)" if sc.get("grade") else None,
                        fixed=fixed, remaining=sorted(remaining, key=lambda x: x["now"]), new=new)
