"""Детерминированная нарезка документа на требования — без обращения к LLM.

Идея взята из второго решения команды: у структурированного документа (пункты с ID,
нумерованные и маркированные списки, строки таблиц, блоки кода под заголовком)
границы требований однозначно задаются разметкой. Нарезка правилами:

* воспроизводима — одинаковые ID ``R-xx`` и строки при каждом прогоне (нужно для
  сравнения с базовым прогоном и для приёмки);
* бесплатна — экономит 1–8 запросов к модели из дневной квоты;
* снимает этап с критического пути — проверка требований стартует сразу,
  параллельно с проверкой набора.

Если документ плохо структурирован (сплошные абзацы, несколько «должен» в одном
фрагменте — типично для PDF/DOCX без списков), :func:`segment` возвращает
``None`` и конвейер режет документ моделью, как раньше.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .loader import Document, clean_inline

# разделы-паспорта и служебные блоки шаблона: это не требования к системе
META_SECTION = re.compile(
    r"общие сведения|сведения о документе|паспорт документа|ревью требовани|согласующ|лист согласовани|"
    r"история изменени|лист изменени|лист регистрации|утверждени|подпис|глоссари|термины и определени|^\s*(?:\d+(?:\.\d+)*\.?\s*)?термины\s*$|"
    r"содержание|оглавлени", re.I)
# служебные строки таблиц параметров (кто автор, где код), а не свойства системы
META_KEY = re.compile(
    r"^(author|developer|gitlab( project)?|framework|автор|разработчик|исполнитель|задача в jira|jira|"
    r"business owner.*|product owner.*|аналитик|ответственн.*|версия( документа)?|дата( документа)?)$", re.I)

_ID = r"[A-ZА-ЯЁ][A-ZА-ЯЁa-zа-яё0-9]{0,9}(?:[-_.][A-ZА-ЯЁ0-9]{1,6})*[-_.]\d{1,4}(?:\.\d{1,3})*"
LEAD_ID = re.compile(rf"^\s*(?:[*\-+•]\s+)?(?:\*\*|__)?\[?({_ID})\]?(?:\*\*|__)?[.:)]?(?:\*\*|__)?(?=\s|$)\s*(.*)$")
BOLD_CODE = re.compile(r"^\s*(?:\*\*|__)(\d{3})\.?(?:\*\*|__)\.?(?=\s|$)\s*(.*)$")  # **200.** Ответ …
NUMBERED = re.compile(r"^\s*(\d{1,3})[.)]\s+(\S.*)$")
CLAUSE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,3}){1,4})\.?\s+(\S.*)$")  # 3.1.2 Система должна …
BULLET = re.compile(r"^\s*[*\-+•–·▪◦]\s+(\S.*)$")
FENCE = re.compile(r"^\s*(```|~~~)")
TABLE_RULE = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?$")
HEAD_ID = re.compile(rf"^(?:(\d{{3}})\b|({_ID})\b)")
CONNECTORS = {"или", "либо", "и", "or", "and"}
MODAL = re.compile(r"\b(должен|должна|должно|должны|обязан\w*|shall|must)\b", re.I)

KIND_RULES = [
    (r"критери\w* при[её]м|acceptance", "acceptance"),
    (r"нефункциональ|non-?functional|производительност|надёжност|надежност|безопасност", "nonfunctional"),
    (r"к данным|модел\w* данных|^данные|data model", "data"),
    (r"интеграц", "integration"),
    (r"дизайн|\bui\b|\bux\b|интерфейс пользовател|экран", "ui"),
    (r"bpmn|бизнес-процесс|процесс", "process"),
    (r"архитектур|sequence|диаграмм|^схема", "architecture"),
    (r"\bapi\b|\brest\b|параметр|запрос|ответ|статус|метод|endpoint|request|response|body", "api"),
    (r"^цел[ьи]|бизнес-требовани|business", "business"),
    (r"ограничени|особые правила|правила|лимит|constraint", "constraint"),
    (r"тестировани", "acceptance"),
]


@dataclass
class Segment:
    start: int
    end: int
    doc_id: str | None
    section: str
    kind: str
    quote: str
    summary: str


@dataclass
class _Block:
    lines: list[int] = field(default_factory=list)
    doc_id: str | None = None
    lead: bool = False      # начинается с маркера/ID (пункт), а не обычный абзац
    id_only: bool = False   # строка-метка без текста (например, «**404**» перед примером)
    code_only: bool = True


def _norm(s: str) -> str:
    return s.lower().replace("ё", "е")


def kind_of(section: str) -> str:
    parts = [p.strip() for p in section.split(" › ") if p.strip()]
    for part in reversed(parts):  # сначала ближайший заголовок
        p = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", _norm(part))  # «2. Цель» → «цель»
        for rx, kind in KIND_RULES:
            if re.search(rx, p):
                return kind
    return "functional"


def _cells(row: str) -> list[str]:
    s = row.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _looks_like_header(cells: list[str], following: list[str]) -> bool:
    """Первая строка таблицы — шапка: короткие подписи без чисел, столбцов столько же, сколько в данных."""
    plain = [_plain(c) for c in cells]
    return (len(cells) == len(following) and len(cells) >= 2 and all(plain)
            and all(len(c) <= 40 and not re.search(r"\d", c) for c in plain))


def _plain(s: str) -> str:
    return clean_inline(s).replace("`", "").strip()


def _shorten(s: str, limit: int = 110) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= limit:
        return s
    cut = s[:limit].rsplit(" ", 1)[0].rstrip(",;:—- ")
    return cut + "…"


def _is_table(s: str) -> bool:
    return s.startswith("|") and s.count("|") >= 2


def _ends_sentence(s: str) -> bool:
    return bool(re.search(r"[.!?;:]\s*(\*\*)?$", s.strip()))


def _depth(section: str) -> int:
    return len([p for p in section.split(" › ") if p.strip()])


def _groups(doc: Document) -> list[tuple[int | None, list[int]]]:
    """(строка заголовка, строки тела до следующего заголовка)."""
    out: list[tuple[int | None, list[int]]] = []
    head, body = None, []
    for ln in doc.lines:
        if ln.is_heading:
            out.append((head, body))
            head, body = ln.no, []
        else:
            body.append(ln.no)
    out.append((head, body))
    return [(h, b) for h, b in out if h is not None or b]


def _blocks(doc: Document, body: list[int]) -> list[_Block]:
    blocks: list[_Block] = []
    cur: _Block | None = None
    in_fence = False

    def close() -> None:
        nonlocal cur
        if cur and cur.lines:
            blocks.append(cur)
        cur = None

    for i, no in enumerate(body):
        s = doc.line(no).text.strip()
        if in_fence:
            cur.lines.append(no)
            if FENCE.match(s):
                in_fence = False
            continue
        if FENCE.match(s):
            in_fence = True
            if cur is None:
                cur = _Block()
            cur.lines.append(no)
            continue
        if not s or s in ("---", "***", "___"):
            if not (cur and cur.id_only):
                close()
            continue
        if _is_table(s):
            close()
            nxt = doc.line(body[i + 1]).text.strip() if i + 1 < len(body) else ""
            if TABLE_RULE.match(s) or TABLE_RULE.match(nxt):
                continue  # разделитель или шапка таблицы
            cells = _cells(s)
            prv = doc.line(body[i - 1]).text.strip() if i else ""
            if (not _is_table(prv) and _is_table(nxt) and not TABLE_RULE.match(nxt)
                    and _looks_like_header(cells, _cells(nxt))):
                continue  # шапка таблицы без разделителя Markdown (PDF, DOCX)
            if not any(_plain(c) for c in cells) or META_KEY.match(_plain(cells[0]).rstrip(":")):
                continue
            first = cells[0].strip()
            did = None
            m = re.fullmatch(r"\*{0,2}`([^`]{1,64})`\*{0,2}", first)
            if m:
                did = m.group(1)
            elif len(first) <= 64 and (re.fullmatch(_ID, _plain(first))
                                       or re.fullmatch(r"[a-z][A-Za-z0-9_]{1,40}", _plain(first))):
                did = _plain(first)  # ID требования или имя поля в коде (cardId, limit_kzt) — PDF/DOCX без `…`
            blocks.append(_Block([no], did, lead=True, code_only=False))
            continue
        if _norm(s) in CONNECTORS:
            if cur:
                cur.lines.append(no)
            continue
        # ID стоит в начале строки: регулярные выражения видят только первые 200 символов — это и быстрее,
        # и защищает от квадратичного перебора на специально длинной строке вида «A.1.1.1…»
        head, tail = s[:200], s[200:]
        m = LEAD_ID.match(head) or BOLD_CODE.match(head)
        did, rest = (m.group(1), m.group(2) + tail) if m else (None, s)
        if not m:
            m2 = CLAUSE.match(head) or NUMBERED.match(head)
            if m2:
                did, rest = m2.group(1), m2.group(2) + tail
                if re.fullmatch(r"[1-5]\d\d", did):  # «401.» — код ответа HTTP, а не номер пункта
                    pass
                elif "." not in did:  # «1.» в списке — номер пункта внутри раздела
                    last = doc.line(no).section.split(" › ")[-1].strip()
                    did = f"{last}, п. {did}" if last else f"п. {did}"
                m = m2
            elif BULLET.match(head):
                m, rest = BULLET.match(head), BULLET.match(head).group(1) + tail
        if m:
            close()
            cur = _Block([no], did, lead=True, id_only=not _plain(rest), code_only=False)
            continue
        prev = doc.line(body[i - 1]).text.strip() if i else ""
        if cur and not cur.code_only and (cur.id_only or not _ends_sentence(prev) or s[:1].islower()):
            cur.lines.append(no)  # продолжение абзаца или пункта (перенос строки в PDF)
            cur.id_only = False
            continue
        close()
        cur = _Block([no], code_only=False)
    close()
    return blocks


def _quote(doc: Document, lines: list[int]) -> str:
    parts = []
    for no in lines:
        t = doc.line(no).text
        if FENCE.match(t.strip()):
            continue
        t = _plain(t)
        if t:
            parts.append(t)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _summary(doc: Document, b: _Block, quote: str) -> str:
    text = doc.line(b.lines[0]).text.strip()
    if _is_table(text):
        return _shorten(" · ".join(c for c in (_plain(x) for x in _cells(text)) if c))
    s = quote
    if b.doc_id and s.startswith(b.doc_id):
        s = s[len(b.doc_id):].lstrip(" .:)—-")
    return _shorten(s or quote)


def segment(doc: Document) -> tuple[list[Segment] | None, str]:
    """Возвращает (фрагменты, пояснение) или (None, причина) — тогда нужна нарезка моделью."""
    segs: list[Segment] = []
    skipped_meta = 0
    groups = _groups(doc)
    for gi, (head, body) in enumerate(groups):
        section = doc.line(head).section if head else (doc.line(body[0]).section if body else "")
        if any(META_SECTION.search(p) for p in section.split(" › ")):
            skipped_meta += 1
            continue
        blocks = _blocks(doc, body)
        if not blocks:
            continue
        # вводный текст документа или части (H1/H2 с подразделами) — контекст, а не требование
        has_children = gi + 1 < len(groups) and groups[gi + 1][0] is not None and \
            _depth(doc.line(groups[gi + 1][0]).section) > _depth(section)
        intro = head is None or (_depth(section) <= 2 and has_children)
        head_text = _plain(doc.line(head).text.lstrip("#")) if head else ""
        hm = HEAD_ID.match(head_text[:120])
        head_id = (hm.group(1) or hm.group(2)) if hm else None
        for bi, b in enumerate(blocks):
            if intro and not b.lead:
                continue
            text0 = _plain(doc.line(b.lines[0]).text)
            if len(b.lines) == 1 and not b.doc_id and text0.endswith(":") and len(text0) <= 40:
                continue  # подпись к следующему списку («Ответы:»), а не требование
            lines = b.lines
            did = b.doc_id
            if bi == 0 and head and not did and head_id:
                did = head_id
            if bi == 0 and head and b.code_only and lines[0] == head + 1:
                lines = [head] + lines  # пример/схема под заголовком: заголовок — часть требования
            quote = _quote(doc, lines)
            if not quote:
                continue
            segs.append(Segment(lines[0], lines[-1], did, section, kind_of(section), quote[:800],
                                _summary(doc, _Block(lines, did), quote)))
    if len(segs) < 3:
        return None, f"по разметке выделено фрагментов: {len(segs)} — документ слабо структурирован"
    coarse = [s for s in segs if len(s.quote) > 700 or len(MODAL.findall(s.quote)) >= 2]
    if len(coarse) > max(1, 0.15 * len(segs)):
        return None, (f"{len(coarse)} из {len(segs)} фрагментов — крупные абзацы с несколькими "
                      f"требованиями; нужна смысловая нарезка")
    note = f"по разметке документа: {len(segs)} фрагментов"
    if skipped_meta:
        note += f"; служебных разделов пропущено: {skipped_meta}"
    return segs, note
