"""A normalized document as a list of units with exact positions in its text.

Every chunking strategy starts here. A unit is one rendered block: a heading,
paragraph, footnote, box, or a table; a table unit also knows where its header
lines and each of its rows sit in the text. Positions are what lets any chunk,
however its own text is written, point back at the source text (`sources`), and
golden-set quotes are mapped to chunks through those positions.
"""
from dataclasses import dataclass, field

from h3rag.normalize.render import render_block, table_header_lines, table_row_line
from h3rag.normalize.schema import Document

PROSE_KINDS = ("heading", "paragraph", "footnote", "box")


@dataclass
class Row:
    index: int  # position in the table's rows
    start: int
    end: int
    cells: list[str]
    versions: list[str]
    entity: str | None
    refs: dict = field(default_factory=dict)  # column -> entity ids the cell names


@dataclass
class Unit:
    kind: str  # heading | paragraph | footnote | box | table
    start: int
    end: int
    text: str  # the document text in [start, end)
    versions: list[str]  # marks on the block itself
    page: int | None
    columns: list[str] | None = None  # table: column names, None without a header
    header: tuple[int, int] | None = None  # table: header lines (with the |---| line)
    rows: list[Row] = field(default_factory=list)  # table


def document_units(doc: dict) -> list[Unit]:
    """Units of a normalized document (a dict as read from data/normalized/*.jsonl)."""
    d = Document.from_dict(doc)
    spans = iter(doc["spans"])
    units = []
    for block in d.blocks:
        if not render_block(block).strip():
            continue  # the renderer skips empty blocks, so they have no span
        span = next(spans)
        start, end = span["start"], span["end"]
        unit = Unit(kind=block.type, start=start, end=end, text=d.text[start:end],
                    versions=list(span["versions"]), page=span["page"])
        if block.type == "table":
            _locate_table_lines(d.text, block, unit)
        units.append(unit)
    return units


def _locate_table_lines(text, block, unit):
    """Find the header and every row of a table block by their rendered lines."""
    pos = unit.start
    header = table_header_lines(block)
    if header:
        joined = "\n".join(header)
        assert text.startswith(joined, pos), (unit.start, joined[:40])
        unit.header = (pos, pos + len(joined))
        unit.columns = list(block.columns)
        pos += len(joined)
    for i, row in enumerate(block.rows or []):
        line = table_row_line(block, row)
        if not line.strip():
            continue
        at = text.find(line, pos, unit.end)
        assert at >= 0, (unit.start, line[:40])
        unit.rows.append(Row(index=i, start=at, end=at + len(line), cells=list(row.cells),
                             versions=list(row.versions), entity=row.entity, refs=dict(row.refs)))
        pos = at + len(line)
