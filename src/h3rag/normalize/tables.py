"""Clean a detected PDF table into named columns and rows.

`page.find_tables()` builds one grid from every vertical rule on the page, so
header cells and data cells often land in different grid columns: a header
label spans three grid columns, a value sits one column left of its label.
Matching cells by grid index breaks on that; matching by geometry does not.
Every header label covers an x-range, the lowest labels are the columns, and
each data cell goes to the label it overlaps most.

Rows need the same treatment. One logical record (a hero with three starting
troop stacks) spans several grid rows that are nested inside the record's
tallest cell, and a vertically merged cell (the level shared by a creature and
its upgrade) belongs to more than one record. So grid rows are first grouped
into records by geometry, then each record becomes one output row.
"""
import re
from dataclasses import dataclass, field

from h3rag.normalize.schema import TableRow

NUMERIC = re.compile(r"^(?=.*\d)[\s\d+\-–—.,%/()x×:]+$")
MARK = re.compile(r"^\[(SoD|HotA|RoE)\]\s*")
MAX_HEADER_ROWS = 4
NOTE_WIDTH = 0.8  # a lone cell this wide is a note row ("1 – ..."), not data


@dataclass
class Cell:
    text: str
    x0: float
    x1: float
    y0: float = 0.0
    y1: float = 0.0
    bold: bool = False
    marks: list[str] = field(default_factory=list)

    @property
    def marked_text(self):
        prefix = "".join("[" + m + "] " for m in self.marks)
        return (prefix + self.text).strip()


@dataclass
class TableResult:
    columns: list[str]
    rows: list[TableRow]
    leaves: list[tuple[float, float, str]]  # (x0, x1, name) of every column before pruning
    had_header: bool
    fake: bool  # a bordered text box, not a table
    keep: list[int] = field(default_factory=list)  # indices into `leaves` of the kept columns
    notes: list[str] = field(default_factory=list)  # full-width note rows, emitted after the table


def _filled(row):
    return [c for c in row if c.text or c.marks]


# ---------- header ----------

def _refines(row, labels):
    """True if a label of an earlier header row spans two or more cells of this row."""
    for x0, x1, _ri, _txt in labels:
        inside = [c for c in _filled(row) if c.x0 >= x0 - 2 and c.x1 <= x1 + 2]
        if len(inside) >= 2:
            return True
    return False


def header_row_count(rows):
    """Header = leading bold rows, plus non-bold rows that split an earlier label.

    The second rule catches sub-headers like "мин. | макс." under "Урон".
    """
    labels, n = [], 0
    for ri, row in enumerate(rows[:MAX_HEADER_ROWS]):
        filled = _filled(row)
        if not filled:
            n += 1
            continue
        if any(NUMERIC.match(c.text) for c in filled):
            break
        all_bold = all(c.bold for c in filled)
        if ri == 0 and not all_bold:
            break
        if not all_bold and not _refines(row, labels):
            break
        labels += [(c.x0, c.x1, ri, c.text) for c in filled]
        n += 1
    if n >= len(rows):  # nothing but header-like rows: call it headerless
        return 0
    return n


def leaf_columns(header_rows):
    labels = [(c.x0, c.x1, ri, c.text) for ri, row in enumerate(header_rows) for c in row if c.text]
    leaves = []
    for x0, x1, ri, txt in labels:
        has_child = any(l[2] > ri and l[0] >= x0 - 2 and l[1] <= x1 + 2 for l in labels)
        if has_child:
            continue
        mid = (x0 + x1) / 2
        ancestors = sorted((l for l in labels if l[2] < ri and l[0] - 2 <= mid <= l[1] + 2), key=lambda l: l[2])
        name = " / ".join([a[3] for a in ancestors] + [txt])
        leaves.append((x0, x1, name))
    leaves.sort()
    return leaves


def columns_from_body(rows):
    """Headerless table: take column extents from the row with the most cells."""
    if not rows:
        return []
    widest = max(rows, key=lambda r: len(_filled(r)))
    return sorted((c.x0, c.x1, "") for c in _filled(widest))


# ---------- cells to columns ----------

def _score(cell, leaf):
    overlap = min(cell.x1, leaf[1]) - max(cell.x0, leaf[0])
    if overlap > 0:
        return overlap
    return -abs((cell.x0 + cell.x1) / 2 - (leaf[0] + leaf[1]) / 2)


def column_of(cell, leaves):
    return max(range(len(leaves)), key=lambda i: _score(cell, leaves[i]))


def _join(a, b):
    """Join a continuation fragment onto a cell.

    Long text and text that stops mid-sentence is a wrapped line: join with a
    space. Short values are separate items of a multi-line record (a hero's
    second troop stack): join with " / ".
    """
    if not b:
        return a
    if not a:
        return b
    if a.endswith("-"):
        return a + b
    mid_sentence = (a[-1:].isalpha() and a[-1:].islower()) or a.endswith((",", ":", "(")) or b[:1].islower() or b[:1] == "("
    if len(a) > 40 or mid_sentence:
        return a + " " + b
    return a + " / " + b


# ---------- rows to records ----------

@dataclass
class _Record:
    y0: float
    y1: float
    has_key: bool
    cells: list = field(default_factory=list)  # (column, Cell)


def group_records(rows, leaves):
    """Group grid rows into logical records by vertical nesting.

    A row nested inside the current record (it starts above the record's
    bottom) joins it, unless both the row and the record already have their own
    key cell (first column): then it is the next record that happens to sit
    inside a cell shared with the previous one (an upgraded creature under its
    base creature's merged "level" cell).
    """
    records = []
    for row in rows:
        filled = _filled(row)
        if not filled:
            continue
        placed = [(column_of(c, leaves), c) for c in filled]
        has_key = any(col == 0 for col, _ in placed)
        y0 = min(c.y0 for c in filled)
        y1 = max(c.y1 for c in filled)
        cur = records[-1] if records else None
        nested = cur is not None and y0 < cur.y1 - 1
        key_only = all(col == 0 for col, _ in placed)
        if nested and (not (has_key and cur.has_key) or key_only):
            cur.cells += placed
            cur.y1 = max(cur.y1, y1)
            cur.has_key = cur.has_key or has_key
        else:
            records.append(_Record(y0, y1, has_key, placed))
    return records


def record_values(records, n_cols):
    """One list of column values per record, plus vertical-merge fill-down."""
    out = []
    for rec in records:
        vals = [""] * n_cols
        for col, cell in sorted(rec.cells, key=lambda pc: (pc[1].y0, pc[1].x0)):
            vals[col] = _join(vals[col], cell.marked_text)
        out.append(vals)
    # a cell taller than its own record spans the next records (merged vertically)
    for i, rec in enumerate(records):
        for col, cell in rec.cells:
            for k in range(i + 1, len(records)):
                mid = (records[k].y0 + records[k].y1) / 2
                if cell.y1 - 1 <= mid:
                    break
                if not out[k][col]:
                    out[k][col] = cell.marked_text
    return out


def _key_continues(prev_key, key):
    """'пегас' after 'Серебряный', '(Королева медуз)' after 'Медуза-королева'."""
    k = MARK.sub("", key).strip()
    return bool(k) and (k[0].islower() or k[0] == "(" or prev_key.rstrip().endswith("-"))


def _join_value(a, b):
    """Two different values of one column in a wrapped record."""
    if NUMERIC.match(a) and NUMERIC.match(MARK.sub("", b).strip()):
        return a + " / " + b  # "2343 / [SoD] 1848": a second value, not a continuation
    if a.endswith("-"):
        return a + b
    return a + " " + b


def merge_name_fragments(rows):
    """Glue records that are only a wrapped piece of the previous record's name.

    When the numeric cells of a creature span the name's wrapped lines, every
    name fragment ("Элементаль" / "шторма" / "(Штормовой" / "элементаль)")
    comes out as its own record with copies of the same numbers.
    """
    out = []
    for vals in rows:
        if out and vals[0] and _key_continues(out[-1][0], vals[0]):
            prev = out[-1]
            pairs = [(a, b) for a, b in zip(prev[1:], vals[1:]) if a or b]
            same = sum(1 for a, b in pairs if a == b)
            if pairs and same >= 0.5 * len(pairs):
                key = prev[0] + vals[0] if prev[0].endswith("-") else prev[0] + " " + vals[0]
                merged = [key]
                for a, b in zip(prev[1:], vals[1:]):
                    merged.append(a if (not b or a == b) else b if not a else _join_value(a, b))
                out[-1] = merged
                continue
        out.append(vals)
    return out


def _is_wrap(vals):
    """A record that only continues text wrapped from the record above."""
    filled = [v for v in vals if v]
    return 0 < len(filled) <= 2 and all(v[:1].islower() and not re.search(r"\d", v) for v in filled)


def merge_rows(rows):
    out = []
    for vals in rows:
        filled = [v for v in vals if v]
        if not filled:
            continue
        if out and _is_wrap(vals):
            out[-1] = [_join(a, b) for a, b in zip(out[-1], vals)]
            continue
        prev_filled = len([v for v in out[-1] if v]) if out else 0
        if out and not vals[0] and len(filled) < max(2, prev_filled / 2):
            out[-1] = [_join(a, b) for a, b in zip(out[-1], vals)]
            continue
        if out and not vals[0]:
            vals = [out[-1][0]] + vals[1:]  # grouped rows: repeat the key cell
        out.append(vals)
    return out


def row_versions(cells):
    found = []
    text = cells[0] if cells else ""
    while True:
        m = MARK.match(text)
        if not m:
            return found
        found.append(m.group(1))
        text = text[m.end():]


def split_notes(rows):
    """Pull out rows made of one cell spanning (almost) the whole table width."""
    cells = [c for row in rows for c in row]
    if not cells:
        return rows, []
    width = max(c.x1 for c in cells) - min(c.x0 for c in cells)
    body, notes = [], []
    for row in rows:
        filled = _filled(row)
        if len(filled) == 1 and filled[0].x1 - filled[0].x0 >= NOTE_WIDTH * width:
            notes.append(filled[0].marked_text)
        else:
            body.append(row)
    return body, notes


def _one_column_text(vals, keep):
    """True if one column holds nearly all the text: prose in a bordered frame."""
    sizes = [sum(len(v[i]) for v in vals) for i in keep]
    total = sum(sizes)
    return total > 0 and max(sizes) >= 0.95 * total


def build_table(cell_rows, leaves=None, header_rows=None):
    """Turn rows of Cells into named columns and TableRows.

    Pass `leaves` of the previous fragment to continue a table that was split by
    a page break: the fragment's own repeated header (if any) is dropped and its
    cells are matched to the inherited columns. `header_rows` overrides header
    detection (0 = the rows are all data).
    """
    had_header = False
    if leaves is None:
        h = header_row_count(cell_rows) if header_rows is None else header_rows
        had_header = h > 0
        leaves = leaf_columns(cell_rows[:h]) if h else []
        body = cell_rows[h:]
        body, notes = split_notes(body)
        if not leaves:
            leaves = columns_from_body(body)
            had_header = False
    else:
        h = header_row_count(cell_rows) if header_rows is None else header_rows
        body, notes = split_notes(cell_rows[h:])
    if not leaves:
        return TableResult([], [], [], had_header, fake=True, notes=notes)

    vals = merge_rows(merge_name_fragments(record_values(group_records(body, leaves), len(leaves))))
    keep = [i for i in range(len(leaves)) if any(v[i] for v in vals)]
    columns = [leaves[i][2] for i in keep]
    rows = [TableRow(cells=[v[i] for i in keep]) for v in vals]
    for r in rows:
        r.versions = row_versions(r.cells)
    fake = len(keep) <= 1 or _one_column_text(vals, keep)
    return TableResult(columns, rows, leaves, had_header, fake, keep, notes)
