"""Чтение документа требований (Markdown/TXT, PDF, DOCX) в нумерованные строки.

Каждая строка получает сквозной номер, номер страницы (для PDF) и путь раздела
(по заголовкам). Через эти номера агент ссылается на конкретные места документа,
а метод :meth:`Document.locate` проверяет, что цитата из ответа модели
действительно есть в документе.
"""
from __future__ import annotations

import hashlib
import os
import re
import zipfile
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

TEXT_EXT = {".md", ".markdown", ".txt", ".text", ".rst"}
SUPPORTED = sorted(TEXT_EXT | {".pdf", ".docx"})

# Пределы входного файла: документ требований не бывает гигабайтным, а парсеры PDF/DOCX на
# специально испорченном файле могут съесть память и время (zip-бомба, тысячи страниц).
MAX_INPUT_MB = float(os.getenv("REQ_MAX_INPUT_MB", "50"))
MAX_PDF_PAGES = int(os.getenv("REQ_MAX_PDF_PAGES", "500"))
MAX_DOCX_UNPACKED_MB = 200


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


# невидимые символы и управление направлением текста (bidi): записаны escape-последовательностями
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u00ad]")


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
    notes: list[str] = field(default_factory=list)  # предупреждения загрузчика (например, страницы-сканы)
    _joined: str = field(default="", repr=False)
    _offsets: list[int] = field(default_factory=list, repr=False)
    _memo: dict = field(default_factory=dict, repr=False)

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
        key = (quote, hint)
        if key not in self._memo:
            self._memo[key] = self._locate(quote or "", hint)
        return self._memo[key]

    def _locate(self, quote: str, hint: int | None) -> Location:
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
        # нечёткий поиск — O(длина документа × длина цитаты): сначала окно вокруг строки, которую назвала
        # модель (на документе в 300 тыс. символов это миллисекунды вместо ~0,5 с), затем весь документ
        if hint and self.valid(hint) and len(self._joined) > 20_000:
            last = min(self.line_count, hint + 40)
            lo = self._offsets[max(1, hint - 40) - 1]
            hi = self._offsets[last - 1] + len(normalize(self.line(last).text)) + 1
            loc = self._fuzzy(nq, lo, hi)
            if loc:
                return loc
        if len(self._joined) <= 60_000:
            return self._fuzzy(nq, 0, len(self._joined)) or Location(0, 0, "none")
        # большой документ: вместо полного прохода — «посев и проверка». Каждая тройка слов цитаты,
        # найденная в документе, голосует за предполагаемое начало цитаты; нечёткое сравнение — только
        # в пяти местах с наибольшим числом голосов
        toks = nq.split()
        grams = [" ".join(toks[i:i + 3]) for i in range(max(1, len(toks) - 2))]
        votes: Counter[int] = Counter()
        for g in grams[:40]:
            shift, i, n = nq.find(g), self._joined.find(g), 0
            while i >= 0 and n < 50:
                votes[max(0, i - shift) // 64] += 1
                i, n = self._joined.find(g, i + 1), n + 1
        best = sorted(votes.items(), key=lambda kv: (-kv[1], abs(self._line_at(kv[0] * 64) - hint) if hint else 0))
        for bucket, _ in best[:5]:
            start = bucket * 64
            loc = self._fuzzy(nq, max(0, start - 200), min(len(self._joined), start + len(nq) + 264))
            if loc:
                return loc
        return Location(0, 0, "none")

    def _fuzzy(self, nq: str, lo: int, hi: int) -> Location | None:
        hay = self._joined[lo:hi]
        m = SequenceMatcher(None, hay, nq, autojunk=False).find_longest_match(0, len(hay), 0, len(nq))
        if m.size >= max(12, int(0.45 * len(nq))):
            a = max(0, m.a - m.b)
            b = min(len(hay), a + len(nq))
            ratio = SequenceMatcher(None, hay[a:b], nq, autojunk=False).ratio()
            if ratio >= 0.6 or m.size >= 0.8 * len(nq):
                return Location(self._line_at(lo + a), self._line_at(max(lo + a, lo + b - 1)), "fuzzy")
        return None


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


def _load_pdf(path: Path) -> tuple[list[Line], str | None, int, list[str]]:
    try:
        import pdfplumber
    except ImportError as e:  # pragma: no cover
        raise DocumentError("Для чтения PDF установите pdfplumber: pip install -r requirements.txt") from e

    entries: list[dict] = []
    scanned: list[int] = []
    try:
        pdf_ctx = pdfplumber.open(path)
    except Exception as e:  # повреждённый или зашифрованный PDF
        raise DocumentError(f"Не удалось открыть PDF {path.name}: {e.__class__.__name__} — файл повреждён "
                            f"или защищён паролем") from e
    with pdf_ctx as pdf:
        meta_title = (pdf.metadata or {}).get("Title")
        n_pages = len(pdf.pages)
        if n_pages > MAX_PDF_PAGES:
            raise DocumentError(f"В PDF {n_pages} страниц — больше предела {MAX_PDF_PAGES} "
                                f"(REQ_MAX_PDF_PAGES); разделите документ")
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
            if not page_entries and page.images:
                scanned.append(pno)  # на странице только изображение — текстового слоя нет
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
    if meta_title and len(meta_title) > 3 and not re.search(r"\.(docx?|pdf|md|html?|txt|rtf)$|^microsoft|^untitled|^без имени",
                                                             meta_title, re.I):
        title = meta_title
    notes = [f"Страницы PDF без текстового слоя (скан, нужен OCR): {', '.join(map(str, scanned[:30]))} — "
             f"их содержимое агент не видит"] if scanned else []
    return _assign_sections(raw), title, n_pages, notes


def _load_docx(path: Path) -> tuple[list[Line], str | None]:
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as e:  # pragma: no cover
        raise DocumentError("Для чтения DOCX установите python-docx: pip install -r requirements.txt") from e

    try:
        with zipfile.ZipFile(path) as z:
            unpacked = sum(i.file_size for i in z.infolist())
    except zipfile.BadZipFile as e:
        raise DocumentError(f"{path.name} не является корректным DOCX (повреждённый ZIP-контейнер)") from e
    if unpacked > MAX_DOCX_UNPACKED_MB * 2 ** 20:
        raise DocumentError(f"DOCX распаковывается в {unpacked / 2 ** 20:.0f} МБ — больше предела "
                            f"{MAX_DOCX_UNPACKED_MB} МБ (возможна zip-бомба)")
    try:
        d = docx.Document(str(path))
    except Exception as e:
        raise DocumentError(f"Не удалось прочитать DOCX {path.name}: {e.__class__.__name__}: {e}") from e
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
    size_mb = p.stat().st_size / 2 ** 20
    if size_mb > MAX_INPUT_MB:
        raise DocumentError(f"Файл {p.name} весит {size_mb:.0f} МБ — больше предела {MAX_INPUT_MB:g} МБ "
                            f"(REQ_MAX_INPUT_MB)")
    pages, notes = None, []
    if ext == ".pdf":
        lines, title, pages, notes = _load_pdf(p)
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
    if not any(ln.text.strip() and not ln.is_heading for ln in lines):
        raise DocumentError(f"В документе {p} только заголовки — нет текста требований для проверки")
    if not title:
        title = next((clean_inline(ln.text) for ln in lines if ln.text.strip()), p.stem)[:150]
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    return Document(path=p, fmt=fmt, title=title, lines=lines, sha256=sha, pages=pages, notes=notes)
