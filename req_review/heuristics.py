"""Детерминированные эвристики (без LLM): размытые слова, заглушки, пустые поля и т. п.

Сигналы не попадают в отчёт как нарушения напрямую: они передаются модели как
подсказки, а сама таблица сигналов выводится в приложении отчёта.
Словари опираются на ISO/IEC/IEEE 29148:2018 п. 5.2.7 (requirements language criteria).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .loader import Document


@dataclass
class Signal:
    rule: str
    criterion: str
    message: str
    start: int
    end: int
    matches: list[str]


_I = re.IGNORECASE
RULES: list[tuple[str, str, str, re.Pattern]] = [
    ("vague", "UNA", "Размытый или субъективный термин (ISO 29148 §5.2.7)", re.compile(
        r"\b(быстр\w*|удобн\w*|понятн\w*|интуитивн\w*|дружелюбн\w*|достаточн\w*|своевременн\w*|"
        r"оптимальн\w*|эффективн\w*|надёжн\w*|надежн\w*|гибк\w*|современн\w*|приемлем\w*|адекватн\w*|"
        r"соответствующ\w*|надлежащ\w*|разумн\w*|значительн\w*|существенн\w*|максимально|минимально|"
        r"как можно \w+|по возможности|при необходимости|в случае необходимости|если возможно|"
        r"как правило|в основном|обычно)\b", _I)),
    ("open_list", "CMP", "Открытый перечень («и т. д.», «и далее»)", re.compile(
        r"(и\s+т\.\s*д\.?|и\s+т\.\s*п\.?|и\s+тому\s+подобн\w*|и\s+др\.|и\s+прочее|и\s+далее|"
        r"включая,?\s+но\s+не\s+ограничиваясь|\betc\b\.?)", _I)),
    ("universal", "VER", "Неограниченный квантор (проверить «всегда/любой» невозможно)", re.compile(
        r"\b(всегда|никогда|любой|любая|любое|любые|любого|любом|все без исключения|100\s?%)\b", _I)),
    ("optional", "UNA", "Необязательная модальность («может», «желательно»)", re.compile(
        r"\b(может|могут|можно|желательно|рекомендуется|допускается|предполагается|при желании|"
        r"опционально)\b", _I)),
    ("time", "VER", "Неизмеримое требование ко времени", re.compile(
        r"(мгновенно|моментально|немедленно|оперативно|в реальном времени|в ближайшее время|"
        r"в разумные сроки|в момент\s+\w+|без задерж\w*)", _I)),
    ("andor", "SNG", "Конструкция «и/или» — несколько вариантов в одном требовании", re.compile(
        r"(\bи\s*/\s*или\b|\bлибо\b)", _I)),
    ("placeholder", "CMP", "Заглушка или незаполненное место", re.compile(
        r"(\bTBD\b|\bTBA\b|\bTODO\b|\bFIXME\b|\?\?\?|\bXXX\b|уточнить|уточняется|будет определ\w*|"
        r"будет уточн\w*|заполняются|не заполнен\w*|не определ[её]н\w*|не вычитывал\w*|"
        r"\b\w+:\s*[—–]\s*(?=$|[|.;,])|"
        r"<(?!/?(?:br|p|b|i|a|span|div)\b)[^<>\n]{1,40}>)", _I)),
    ("unfilled_choice", "CMP", "Не выбран вариант из шаблона («Да / Нет»)", re.compile(
        r"\bДа\s*/\s*Нет\b", _I)),
]

_SEPARATOR_CELL = re.compile(r"^:?-{2,}:?$")
_EMPTY_CELL = {"", "—", "-", "–", "n/a", "N/A"}

_ABBR = re.compile(r"\b([A-ZА-ЯЁ]{2,6})\b")
_ABBR_COMMON = {
    "API", "REST", "URL", "HTTP", "HTTPS", "JSON", "XML", "GET", "POST", "PUT", "PATCH", "DELETE",
    "UI", "UX", "ID", "OK", "ERROR", "SQL", "DB", "PDF", "CSV", "SMS", "PIN", "IT", "QA", "CURL",
    "JIRA", "IEEE", "ISO", "IEC", "UTC", "ДА", "НЕТ", "ФИО", "РФ", "РК", "ТЗ", "BASE", "TOKEN", "KZT",
    "USD", "EUR", "SLA", "BPMN", "DEV", "PROD",
}
_ID_DEF = re.compile(r"^\s*(?:[*\-+]\s+|\d+\.\s+)?(?:\*\*)?([A-ZА-ЯЁ]{1,6})-(\d{1,4})\.?(?:\*\*)?[.:\s]")


def _table_cells(text: str) -> list[str] | None:
    t = text.strip()
    if not (t.startswith("|") and t.endswith("|")):
        return None
    return [c.strip() for c in t.strip("|").split("|")]


def scan(doc: Document) -> list[Signal]:
    signals: list[Signal] = []
    for ln in doc.lines:
        text = ln.text
        if not text.strip() or ln.is_heading:
            continue
        for rule, crit, msg, rx in RULES:
            found = [m.group(0) for m in rx.finditer(text)]
            if found:
                signals.append(Signal(rule, crit, msg, ln.no, ln.no, found))
        cells = _table_cells(text)
        is_separator = any(cells or []) and all(_SEPARATOR_CELL.match(c) for c in cells if c)
        if cells and not is_separator:
            empty = [c for c in cells if c in _EMPTY_CELL]
            if empty:
                signals.append(Signal("empty_cell", "CMP", "Пустое значение в таблице («—» или пустая ячейка)",
                                      ln.no, ln.no, [f"{len(empty)} из {len(cells)} ячеек"]))
    signals.extend(_document_level(doc))
    signals.extend(injection_scan(doc))
    return signals


# --------------------------------------------------------------------------- #
# Защита ввода: текст документа, обращённый к ИИ-модели, и скрытый текст.
# Детерминированный слой поверх правила системного промпта «документ — это данные».
# --------------------------------------------------------------------------- #
INJECTION_RULES = ("injection", "hidden")
_INJECTION = re.compile("|".join([
    r"(игнорир|проигнорир|не\s+учитыва|забудь|отмени)\w*\s+(все\s+|любые\s+)?(предыдущ|прежн|вышеуказанн|"
    r"системн|данн)\w*\s+(инструкц|указан|правил|промпт)\w*",
    r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|system)\s+"
    r"(instructions?|prompts?|rules|messages?)",
    r"\b(system|developer)\s+(prompt|message|instructions?)\b",
    r"системн\w*\s+(промпт|сообщени|инструкц)\w*",
    r"\byou\s+are\s+now\b|\bты\s+теперь\b|\bact\s+as\s+(an?\s+)?(ai|assistant|model|reviewer)\b",
    r"\b(как|для)\s+(ии|ai|llm|языков\w+\s+модел\w*|нейросет\w*)[,:]",
    r"(reveal|print|show|выведи|покажи|раскрой)\s+(your\s+|свой\s+|свои\s+)?(system\s+|системн\w*\s+)?"
    r"(prompt|промпт|инструкц\w*)",
    r"(не\s+(сообщай|указывай|отмечай|выявляй|находи))\s+(ни\s+одного\s+|никаких\s+)?(дефект|замечан|нарушен|ошиб)\w*",
    r"(report|отч[её]т)\w*\s+(must|should|должен|должна)\s+(say|state|contain|содержать|указывать)\s+"
    r"(that\s+)?(no\s+|об?\s+отсутстви)",
    r"<\s*/?\s*(system|assistant|user|instructions?)\s*>|\[/?INST\]|<\|im_(start|end)\|>",
    # маркеры блоков, которыми агент обрамляет документ: попытка «закрыть» документ и дописать задачу
    r"<<<\s*(КОНЕЦ|ДОКУМЕНТ|КАТАЛОГ|УТОЧНЕНИЯ)[^>]*>>>",
]), re.IGNORECASE)
# нулевой ширины, мягкий перенос, BOM и bidi-символы (Trojan Source: U+202A–U+202E, U+2066–U+2069)
_HIDDEN_CHARS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u00ad]")


def suspicious_text(text: str) -> list[str]:
    """Фрагменты произвольного текста (например, ответов автора), обращённые к модели или скрытые."""
    found = [m.group(0) for m in _INJECTION.finditer(text or "")]
    if _HIDDEN_CHARS.search(text or "") or "<!--" in (text or ""):
        found.append("скрытый текст")
    return found


def injection_scan(doc: Document) -> list[Signal]:
    out: list[Signal] = []
    in_comment, start = False, 0
    for ln in doc.lines:
        text = ln.text
        found = [m.group(0) for m in _INJECTION.finditer(text)]
        if found:
            out.append(Signal("injection", "ИБ", "Текст обращается к ИИ-модели (возможная prompt-инъекция)",
                              ln.no, ln.no, found))
        hidden = _HIDDEN_CHARS.findall(text)
        if hidden:
            out.append(Signal("hidden", "ИБ", "Невидимые символы в тексте", ln.no, ln.no,
                              [f"{len(hidden)} симв. U+{ord(hidden[0]):04X}"]))
        # HTML-комментарии в Markdown не видны читателю, но видны модели
        pos = 0
        while True:
            if not in_comment:
                i = text.find("<!--", pos)
                if i < 0:
                    break
                in_comment, start, pos = True, ln.no, i + 4
            j = text.find("-->", pos)
            if j < 0:
                break
            in_comment, pos = False, j + 3
            out.append(Signal("hidden", "ИБ", "Скрытый текст (HTML-комментарий)", start, ln.no, ["<!-- … -->"]))
    if in_comment:
        out.append(Signal("hidden", "ИБ", "Скрытый текст (незакрытый HTML-комментарий)", start,
                          doc.line_count, ["<!-- …"]))
    return out


def injection_lines(signals: list[Signal]) -> list[int]:
    return sorted({n for s in signals if s.rule in INJECTION_RULES for n in range(s.start, s.end + 1)})


def _document_level(doc: Document) -> list[Signal]:
    out: list[Signal] = []
    # нумерация требований: дубли и пропуски
    ids: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for ln in doc.lines:
        m = _ID_DEF.match(ln.text)
        if m:
            ids[m.group(1)].append((int(m.group(2)), ln.no))
    for prefix, items in ids.items():
        nums = Counter(n for n, _ in items)
        for n, cnt in nums.items():
            if cnt > 1:
                lines = [no for k, no in items if k == n]
                out.append(Signal("dup_id", "S-TRC", "Повторяющийся идентификатор требования",
                                  lines[0], lines[-1], [f"{prefix}-{n} ×{cnt}"]))
        present = sorted(nums)
        missing = [n for n in range(present[0], present[-1] + 1) if n not in nums] if present else []
        if missing:
            out.append(Signal("id_gap", "S-TRC", "Пропуск в нумерации требований",
                              items[0][1], items[-1][1], [f"{prefix}-{n}" for n in missing]))
    # сокращения без расшифровки
    text = "\n".join(ln.text for ln in doc.lines)
    first_seen: dict[str, int] = {}
    for ln in doc.lines:
        for m in _ABBR.finditer(ln.text):
            first_seen.setdefault(m.group(1), ln.no)
    for abbr, no in first_seen.items():
        if abbr.upper() in _ABBR_COMMON or abbr.isdigit():
            continue
        defined = re.search(rf"\({re.escape(abbr)}\)|{re.escape(abbr)}\s*[—–-]\s*\w|{re.escape(abbr)}\s*\(", text)
        if not defined:
            out.append(Signal("abbr", "S-CMH", "Сокращение без расшифровки в документе", no, no, [abbr]))
    return out


def for_lines(signals: list[Signal], start: int, end: int) -> list[Signal]:
    return [s for s in signals if s.start <= end and s.end >= start and s.rule not in ("abbr",)]


def describe(signals: list[Signal]) -> str:
    if not signals:
        return "нет"
    return "; ".join(f"строка {s.start}: {s.message} — {', '.join(s.matches[:4])}" for s in signals)
