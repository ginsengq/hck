"""Чтение документа требований (Markdown/TXT, PDF, DOCX) в нумерованные строки.

Каждая строка получает сквозной номер, номер страницы (для PDF) и путь раздела
(по заголовкам). Через эти номера агент ссылается на конкретные места документа,
а метод :meth:`Document.locate` проверяет, что цитата из ответа модели
действительно есть в документе.
"""
from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

TEXT_EXT = {".md", ".markdown", ".txt", ".text", ".rst"}
SUPPORTED = sorted(TEXT_EXT | {".pdf", ".docx"})


class DocumentError(RuntimeError):
    pass


@dataclass
class Line:
    no: int
    text: str
    page: int | None = None
    section: str = ""
    is_heading: bool = False


@dataclass
class Location:
    start: int
    end: int
    match: str  # exact | fuzzy | lines | none


# --------------------------------------------------------------------------- #
# нормализация текста для поиска цитат
# --------------------------------------------------------------------------- #
_QUOTES = re.compile(r"[«»“”„‟\"'‘’`]")
_DASHES = re.compile(r"[‐-―−]")
_MARKUP = re.compile(r"[*_#>|\\]+")
_DIGIT_SPACE = re.compile(r"(?<=\d) (?=\d{3}(?!\d))")
_WS = re.compile(r"\s+")


_INVISIBLE = re.compile(r"[​-‏⁠-⁤﻿­]")


def normalize(s: str) -> str:
    s = _INVISIBLE.sub("", s)
    s = s.replace(" ", " ").replace(" ", " ").replace(" ", " ")
    s = s.replace("ё", "е").replace("Ё", "Е").replace("…", "...")
    s = _QUOTES.sub("", s)
    s = _DASHES.sub("-", s)
    s = _MARKUP.sub(" ", s)
    s = _WS.sub(" ", s)
    s = _DIGIT_SPACE.sub("", s)
    return s.strip().lower()


def clean_inline(s: str) -> str:
    """Убирает Markdown-разметку для показа цитат в отчёте (у строк таблиц — внешние «|»)."""
    s = re.sub(r"\*\*|__", "", s)
    s = re.sub(r"^\s*(?:[*\-+]\s+|#{1,6}\s+|>\s*)", "", s)
    s = _WS.sub(" ", s).strip()
    if s.startswith("|") and s.endswith("|") and len(s) > 2:
        s = s[1:-1].strip()
    return s


@dataclass
class Document:
    path: Path
    fmt: str
    title: str
    lines: list[Line]
    sha256: str
    pages: int | None = None
    _joined: str = field(default="", repr=False)
    _offsets: list[int] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        parts, offsets, pos = [], [], 0
        for ln in self.lines:
            offsets.append(pos)
            n = normalize(ln.text)
            parts.append(n)
            pos += len(n) + 1
        self._joined = " ".join(parts)
        self._offsets = offsets

    # ------------------------------------------------------------------ utils
    @property
    def line_count(self) -> int:
        return len(self.lines)

    def line(self, no: int) -> Line:
        return self.lines[max(1, min(no, len(self.lines))) - 1]

    def valid(self, no: int) -> bool:
        return 1 <= no <= len(self.lines)

    def text(self, start: int, end: int | None = None) -> str:
        end = end or start
        return "\n".join(self.line(i).text for i in range(start, end + 1))

    def numbered(self, start: int = 1, end: int | None = None) -> str:
        end = end or len(self.lines)
        out, page = [], None
        for ln in self.lines[start - 1:end]:
            if ln.page is not None and ln.page != page:
                page = ln.page
                out.append(f"----- страница {page} -----")
            out.append(f"{ln.no:04d}| {ln.text}")
        return "\n".join(out)

    def chunks(self, max_chars: int = 24000) -> list[tuple[int, int]]:
        """Делит документ на фрагменты, стараясь резать по заголовкам."""
        total = sum(len(ln.text) + 7 for ln in self.lines)
        if total <= max_chars:
            return [(1, len(self.lines))]
        ranges, start, size, last_heading = [], 1, 0, None
        for ln in self.lines:
            if ln.is_heading and ln.no > start:
                last_heading = ln.no
            size += len(ln.text) + 7
            if size > max_chars and ln.no > start:
                cut = last_heading if last_heading and last_heading > start + 5 else ln.no
                ranges.append((start, cut - 1))
                start, last_heading = cut, None
                size = sum(len(self.line(i).text) + 7 for i in range(start, ln.no + 1))
        ranges.append((start, len(self.lines)))
        return ranges

    def short_section(self, no: int, depth: int = 2) -> str:
        sec = self.line(no).section
        if not sec:
            return ""
        return " › ".join(sec.split(" › ")[-depth:])

    def ref(self, start: int, end: int | None = None, section: bool = True) -> str:
        end = end if end and end >= start else start
        s = f"строка {start}" if start == end else f"строки {start}–{end}"
        ln = self.line(start)
        if ln.page is not None:
            s = f"с. {ln.page}, {s}"
        if section:
            sec = self.short_section(start)
            if sec:
                s += f" ({sec})"
        return s

    # ------------------------------------------------------------- quotes
    def _line_at(self, idx: int) -> int:
        return max(1, bisect_right(self._offsets, idx))

    def locate(self, quote: str, hint: int | None = None) -> Location:
        """Находит цитату в документе. Возвращает строки и качество совпадения."""
        quote = quote or ""
        parts = [p for p in re.split(r"\.\.\.|…", quote) if len(normalize(p)) >= 4] or [quote]
        first, last = normalize(parts[0]), normalize(parts[-1])
        if len(first) >= 3:
            hits = [m.start() for m in re.finditer(re.escape(first), self._joined)]
            if hits:
                if hint and len(hits) > 1:
                    hits.sort(key=lambda i: abs(self._line_at(i) - hint))
                idx = hits[0]
                end_idx = idx + len(first)
                if len(parts) > 1:
                    j = self._joined.find(last, end_idx)
                    if j >= 0:
                        end_idx = j + len(last)
                return Location(self._line_at(idx), self._line_at(max(idx, end_idx - 1)), "exact")
        nq = normalize(" ".join(parts))
        if len(nq) < 10:
            return Location(0, 0, "none")
        sm = SequenceMatcher(None, self._joined, nq, autojunk=False)
        m = sm.find_longest_match(0, len(self._joined), 0, len(nq))
        if m.size >= max(12, int(0.45 * len(nq))):
            a = max(0, m.a - m.b)
            b = min(len(self._joined), a + len(nq))
            ratio = SequenceMatcher(None, self._joined[a:b], nq, autojunk=False).ratio()
            if ratio >= 0.6 or m.size >= 0.8 * len(nq):
                return Location(self._line_at(a), self._line_at(max(a, b - 1)), "fuzzy")
        return Location(0, 0, "none")


# --------------------------------------------------------------------------- #
# загрузка
# --------------------------------------------------------------------------- #
_MD_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")


def _assign_sections(raw: list[tuple[str, int | None, int | None]]) -> list[Line]:
    """raw: (текст, уровень заголовка или None, страница)."""
    stack: list[tuple[int, str]] = []
    lines: list[Line] = []
    for i, (text, level, page) in enumerate(raw, 1):
        if level is not None:
            title = clean_inline(text.lstrip("#").strip())
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        section = " › ".join(t for _, t in stack)
        lines.append(Line(no=i, text=text, page=page, section=section, is_heading=level is not None))
    return lines


def _load_text(path: Path) -> tuple[list[Line], str | None]:
    data = path.read_bytes()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            content = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise DocumentError(f"Не удалось определить кодировку файла {path}")
    raw, in_code, title = [], False, None
    for text in content.splitlines():
        text = text.rstrip()
        if text.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _MD_HEADING.match(text)
        level = len(m.group(1)) if m else None
        if level == 1 and title is None:
            title = clean_inline(m.group(2))
        raw.append((text, level, None))
    return _assign_sections(raw), title


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(re.sub(r"\s+", " ", c or "").strip() for c in cells) + " |"


def _load_pdf(path: Path) -> tuple[list[Line], str | None, int]:
    try:
        import pdfplumber
    except ImportError as e:  # pragma: no cover
        raise DocumentError("Для чтения PDF установите pdfplumber: pip install -r requirements.txt") from e

    entries: list[dict] = []
    with pdfplumber.open(path) as pdf:
        meta_title = (pdf.metadata or {}).get("Title")
        n_pages = len(pdf.pages)
        for pno, page in enumerate(pdf.pages, 1):
            try:
                tables = page.find_tables()
            except Exception:
                tables = []
            boxes = [t.bbox for t in tables]
            page_entries = []
            for ln in page.extract_text_lines(return_chars=True):
                cx, cy = (ln["x0"] + ln["x1"]) / 2, (ln["top"] + ln["bottom"]) / 2
                if any(b[0] - 1 <= cx <= b[2] + 1 and b[1] - 1 <= cy <= b[3] + 1 for b in boxes):
                    continue
                chars = [c for c in ln.get("chars", []) if c.get("text", "").strip()]
                sizes = sorted(round(c.get("size", 0), 1) for c in chars) or [0]
                bold = sum("bold" in (c.get("fontname") or "").lower() for c in chars) / max(1, len(chars))
                page_entries.append({"top": ln["top"], "text": ln["text"].strip(), "size": sizes[len(sizes) // 2],
                                     "bold": bold > 0.6, "table": False, "page": pno, "n": len(chars)})
            for t in tables:
                try:
                    rows = t.extract()
                except Exception:
                    continue
                for i, row in enumerate(rows):
                    # пустые строки таблицы сохраняем: незаполненный блок — тоже информация
                    top = t.rows[i].bbox[1] if i < len(t.rows) else t.bbox[1] + i
                    page_entries.append({"top": top, "text": _row(row), "size": None, "bold": False,
                                         "table": True, "page": pno, "n": 0})
            page_entries.sort(key=lambda e: e["top"])
            entries.extend(page_entries)

    # колонтитулы и номера страниц
    page_no_re = re.compile(r"^\s*(стр\.?|страница|page)?\s*\d+\s*((из|of|/)\s*\d+)?\s*$", re.I)
    edge: Counter[str] = Counter()
    if n_pages >= 3:
        by_page: dict[int, list[dict]] = {}
        for e in entries:
            by_page.setdefault(e["page"], []).append(e)
        for es in by_page.values():
            for e in es[:2] + es[-2:]:
                edge[re.sub(r"\d+", "#", e["text"])] += 1
    repeated = {k for k, v in edge.items() if v > n_pages / 2}
    entries = [e for e in entries if e["text"] and not page_no_re.match(e["text"])
               and re.sub(r"\d+", "#", e["text"]) not in repeated]

    # заголовки по размеру шрифта
    size_counter: Counter[float] = Counter()
    for e in entries:
        if not e["table"] and e["size"]:
            size_counter[e["size"]] += e["n"]
    body = size_counter.most_common(1)[0][0] if size_counter else 0
    heading_sizes = sorted({e["size"] for e in entries if not e["table"] and e["size"]
                            and e["size"] >= body * 1.12 and len(e["text"]) < 150}, reverse=True)
    level_of = {s: i + 1 for i, s in enumerate(heading_sizes[:5])}
    bold_level = min(len(level_of) + 1, 6)
    raw, title = [], None
    for e in entries:
        level = None
        if not e["table"]:
            if e["size"] in level_of:
                level = level_of[e["size"]]
            elif e["bold"] and len(e["text"]) < 100 and not e["text"].endswith((".", ",", ";", ":")):
                level = bold_level
        if level and title is None:
            title = e["text"]
        raw.append((e["text"], level, e["page"]))
    if meta_title and len(meta_title) > 3 and not re.search(r"\.(docx?|pdf|md)$|^microsoft", meta_title, re.I):
        title = meta_title
    return _assign_sections(raw), title, n_pages


def _load_docx(path: Path) -> tuple[list[Line], str | None]:
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as e:  # pragma: no cover
        raise DocumentError("Для чтения DOCX установите python-docx: pip install -r requirements.txt") from e

    d = docx.Document(str(path))
    raw, title = [], None
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, d)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            m = re.match(r"(heading|заголовок)\s*(\d)", style, re.I)
            level = int(m.group(2)) if m else (0 if style.lower() in ("title", "название") else None)
            if level is None and (child.find(".//{*}numPr") is not None or "list" in style.lower()):
                text = "- " + text
            if level is not None and title is None:
                title = text
            raw.append((text, level, None))
        elif tag == "tbl":
            t = Table(child, d)
            for row in t.rows:
                cells, prev = [], None
                for c in row.cells:
                    if c._tc is prev:
                        continue
                    prev = c._tc
                    cells.append(c.text)
                if any(x.strip() for x in cells):
                    raw.append((_row(cells), None, None))
    return _assign_sections(raw), title


def load_document(path: str | Path) -> Document:
    p = Path(path)
    if not p.is_file():
        raise DocumentError(f"Файл не найден: {p}")
    ext = p.suffix.lower()
    pages = None
    if ext == ".pdf":
        lines, title, pages = _load_pdf(p)
        fmt = "PDF"
    elif ext == ".docx":
        lines, title = _load_docx(p)
        fmt = "DOCX"
    elif ext in TEXT_EXT or ext == "":
        lines, title = _load_text(p)
        fmt = "Markdown" if ext in (".md", ".markdown") else "Текст"
    else:
        raise DocumentError(f"Формат {ext} не поддерживается. Поддерживаются: {', '.join(SUPPORTED)}")
    if not any(ln.text.strip() for ln in lines):
        raise DocumentError(f"В документе {p} не найден текст (возможно, это скан без текстового слоя)")
    if not title:
        title = next((clean_inline(ln.text) for ln in lines if ln.text.strip()), p.stem)[:150]
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    return Document(path=p, fmt=fmt, title=title, lines=lines, sha256=sha, pages=pages)
