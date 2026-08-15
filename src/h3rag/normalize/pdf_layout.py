"""Turn one PDF page into ordered layout elements.

Elements are headings, paragraphs, footnotes, coloured boxes and tables, each
with the version marks found on it. The code is generic: everything specific to
a source (which icon means which game version, which fill colour marks a
version box, which lines are page furniture) comes in through PageSettings.
"""
import re
from dataclasses import dataclass, field

import pymupdf

from h3rag.normalize.schema import Block
from h3rag.normalize.tables import Cell, TableResult, build_table

SUPERSCRIPT = 1  # PyMuPDF span flag bit
BULLET = re.compile(r"^\s*([•●▪◦·]|[-–—]\s|\d+[.)]\s)")
FOOTNOTE = re.compile(r"^\s*\d+(,\s*\d+)*\s+[–—-]\s")
SENTENCE_END = re.compile(r"[.!?:;»)\"]\s*$")


@dataclass
class PageSettings:
    icon_kinds: dict[str, str]  # image digest (hex prefix) -> version label
    box_kinds: dict[tuple, str]  # fill colour (rounded rgb) -> version label
    noise: list[re.Pattern] = field(default_factory=list)  # lines to drop: running headers etc.
    bottom_margin: float = 40.0  # page numbers live here
    min_box: tuple[float, float] = (60.0, 14.0)  # smaller fills are decoration, not boxes


@dataclass
class Span:
    text: str
    rect: pymupdf.Rect
    size: float
    bold: bool


@dataclass
class Line:
    spans: list[Span]
    rect: pymupdf.Rect

    @property
    def text(self):
        return "".join(s.text for s in self.spans)

    @property
    def size(self):
        return max(s.size for s in self.spans)

    @property
    def bold(self):
        real = [s for s in self.spans if s.text.strip()]
        return bool(real) and all(s.bold for s in real)


@dataclass
class Icon:
    rect: pymupdf.Rect
    kind: str


@dataclass
class Element:
    block: Block
    y: float
    table: TableResult | None = None
    table_cells: list | None = None  # raw Cell rows, kept to continue a split table


# ---------- low-level extraction ----------

def _rgb(colour):
    return tuple(round(c, 2) for c in colour)


def _center(rect):
    return pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)


def find_icons(page, icon_kinds):
    icons = []
    for info in page.get_image_info(hashes=True):
        kind = icon_kinds.get(info["digest"].hex()[:12])
        if kind:
            icons.append(Icon(pymupdf.Rect(info["bbox"]), kind))
    return icons


def text_blocks(page_dict, page_height, settings):
    """PyMuPDF text blocks in content-stream order, as lists of Lines.

    Drops rotated lines (the vertical running header), superscripts (footnote
    markers glued to words: "Аделаида1"), empty spans and noise lines.
    """
    blocks = []
    for b in page_dict["blocks"]:
        if b["type"] != 0:
            continue
        lines = []
        for l in b["lines"]:
            if abs(l["dir"][0] - 1) > 0.01:
                continue
            spans = [
                Span(s["text"], pymupdf.Rect(s["bbox"]), s["size"], "Bold" in s["font"])
                for s in l["spans"]
                if s["text"] and not s["flags"] & SUPERSCRIPT
            ]
            if not spans or not "".join(s.text for s in spans).strip():
                continue
            line = Line(spans, pymupdf.Rect(l["bbox"]))
            text = line.text.strip()
            if any(p.search(text) for p in settings.noise):
                continue
            if text.isdigit() and line.rect.y0 > page_height - settings.bottom_margin:
                continue
            lines.append(line)
        if lines:
            blocks.append(lines)
    return blocks


def join_lines(texts):
    out = ""
    for t in texts:
        t = t.strip()
        if not t:
            continue
        if not out:
            out = t
        elif out.endswith("-") and t[:1].islower():
            out += t  # "Олгой-" + "хорхой": a real hyphen, the PDF has no soft hyphens
        else:
            out += " " + t
    return re.sub(r"\s{2,}", " ", out).strip()


def _spans_text(spans):
    """Text of spans laid out in a cell: group into visual lines, then join."""
    spans = sorted(spans, key=lambda s: (round(s.rect.y0), s.rect.x0))
    lines, cur, cur_y = [], [], None
    for s in spans:
        y = round(s.rect.y0)
        if cur_y is None or abs(y - cur_y) <= 2:
            cur.append(s.text)
            cur_y = y if cur_y is None else cur_y
        else:
            lines.append("".join(cur))
            cur, cur_y = [s.text], y
    if cur:
        lines.append("".join(cur))
    return join_lines(lines)


# ---------- tables and boxes ----------

def table_cells(table, spans, icons):
    rows = []
    for row in table.rows:
        cells = []
        for bbox in row.cells:
            if bbox is None:
                continue  # covered by a merged cell
            r = pymupdf.Rect(bbox)
            inside = [s for s in spans if r.contains(_center(s.rect))]
            marks = sorted({i.kind for i in icons if r.contains(_center(i.rect))})
            bold = bool(inside) and all(s.bold for s in inside if s.text.strip())
            cells.append(Cell(_spans_text(inside), r.x0, r.x1, r.y0, r.y1, bold, marks))
        rows.append(cells)
    return rows


def find_tables(page, spans, icons):
    """Detected tables minus "fake" ones: bordered text boxes with one column."""
    found = []
    for t in page.find_tables().tables:
        rect = pymupdf.Rect(t.bbox)
        inside = [s for s in spans if rect.contains(_center(s.rect))]
        cells = table_cells(t, inside, icons)
        result = build_table(cells)
        if result.fake:
            continue
        found.append((rect, result, cells))
    return found


def find_boxes(page, settings, table_rects):
    """Filled rectangles whose colour marks version-specific content."""
    boxes = []
    for g in page.get_drawings():
        fill = g.get("fill")
        if fill is None:
            continue
        kind = settings.box_kinds.get(_rgb(fill))
        if not kind:
            continue
        r = pymupdf.Rect(g["rect"])
        if r.width < settings.min_box[0] or r.height < settings.min_box[1]:
            continue
        if any(t.contains(_center(r)) for t in table_rects):
            continue  # a coloured table cell, handled by the table
        boxes.append((r, kind))
    return boxes


# ---------- paragraphs ----------

def icon_at_start(line, icons):
    for icon in icons:
        overlap = min(icon.rect.y1, line.rect.y1) - max(icon.rect.y0, line.rect.y0)
        if overlap > 2 and line.rect.x0 - 14 <= icon.rect.x0 <= line.rect.x0 + 4:
            return icon.kind
    return None


def is_heading_line(line):
    text = line.text.strip()
    if not line.bold or len(text) > 90 or text.endswith((".", ",", ";")):
        return False
    letters = [ch for ch in text if ch.isalpha()]
    return line.size >= 11.5 or (len(letters) >= 3 and all(ch.isupper() for ch in letters))


def _box_index(rect, boxes):
    return next((i for i, (r, _) in enumerate(boxes) if r.contains(_center(rect))), None)


def split_paragraphs(lines, icons, boxes=()):
    """Split one PyMuPDF block into paragraphs; returns [(lines, versions)]."""
    out, cur, cur_versions = [], [], []
    for line in lines:
        mark = icon_at_start(line, icons)
        new = not cur
        if cur:
            prev = cur[-1]
            gap = line.rect.y0 - prev.rect.y1
            new = (
                mark is not None
                or _box_index(line.rect, boxes) != _box_index(prev.rect, boxes)
                or is_heading_line(line) != is_heading_line(prev)
                or bool(BULLET.match(line.text) or FOOTNOTE.match(line.text))
                or (line.rect.x0 > prev.rect.x0 + 12 and bool(SENTENCE_END.search(prev.text)))
                or gap > 0.8 * prev.size
            )
        if new and cur:
            out.append((cur, cur_versions))
            cur = []
        if not cur:
            cur_versions = [mark] if mark else []
        cur.append(line)
    if cur:
        out.append((cur, cur_versions))
    return out


def classify(lines, versions, page_no):
    text = join_lines([l.text for l in lines])
    if all(is_heading_line(l) for l in lines) and len(lines) <= 2:
        size = max(l.size for l in lines)
        level = 1 if size >= 13.5 else 2 if size >= 11.5 else 3
        return Block("heading", text, page_no, list(versions), level=level)
    kind = "footnote" if FOOTNOTE.match(text) else "paragraph"
    return Block(kind, text, page_no, list(versions))


# ---------- page ----------

def parse_page(page, page_no, settings):
    page_dict = page.get_text("dict")
    icons = find_icons(page, settings.icon_kinds)
    blocks = text_blocks(page_dict, page.rect.height, settings)
    spans = [s for lines in blocks for line in lines for s in line.spans]
    tables = find_tables(page, spans, icons)
    table_rects = [t[0] for t in tables]
    boxes = find_boxes(page, settings, table_rects)

    elements = []
    open_boxes = {}  # box index -> Element
    for lines in blocks:
        lines = [l for l in lines if not any(r.contains(_center(l.rect)) for r in table_rects)]
        if not lines:
            continue
        for para, versions in split_paragraphs(lines, icons, boxes):
            block = classify(para, versions, page_no)
            box_i = _box_index(para[0].rect, boxes)
            if box_i is None:
                elements.append(Element(block, para[0].rect.y0))
                continue
            box_rect, box_kind = boxes[box_i]
            if box_i not in open_boxes:
                marks = {box_kind} | {i.kind for i in icons if box_rect.contains(_center(i.rect))}
                box = Element(Block("box", "", page_no, sorted(marks)), box_rect.y0)
                open_boxes[box_i] = box
                elements.append(box)
            box_block = open_boxes[box_i].block
            box_block.text = (box_block.text + "\n" + block.text).strip()

    for rect, result, cells in tables:
        block = Block("table", "", page_no, columns=result.columns, rows=result.rows)
        el = Element(block, rect.y0, table=result, table_cells=cells)
        pos = next((i for i, e in enumerate(elements) if e.y > rect.y0), len(elements))
        notes = [Element(_note_block(n, page_no), rect.y0 + 0.1 * (k + 1)) for k, n in enumerate(result.notes)]
        elements[pos:pos] = [el] + notes
    return elements


def _note_block(text, page_no):
    versions = []
    while True:
        m = re.match(r"^\[(SoD|HotA|RoE)\]\s*", text)
        if not m:
            break
        versions.append(m.group(1))
        text = text[m.end():]
    return Block("footnote", text, page_no, versions)
