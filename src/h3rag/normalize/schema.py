"""Normalized document schema shared by every source.

A Document is one structural unit of a source: a PDF section taken from the
bookmarks, or an HTML section under one heading. Its `text` is the canonical
plain text that chunking and golden-set evidence quotes refer to, and `spans`
map character ranges of `text` back to the blocks they came from (page, block
type, version marks). Everything else is metadata for filtering and ranking.
"""
from dataclasses import asdict, dataclass, field


@dataclass
class TableRow:
    cells: list[str]
    versions: list[str] = field(default_factory=list)
    entity: str | None = None  # the entity the row is about (its key cell)
    refs: dict[str, list[str]] = field(default_factory=dict)  # column -> entities the cell names


@dataclass
class Block:
    type: str  # heading | paragraph | footnote | box | table
    text: str = ""
    page: int | None = None
    versions: list[str] = field(default_factory=list)  # marks found on the block itself
    level: int | None = None  # heading level, 1 = biggest
    columns: list[str] | None = None  # table only
    rows: list[TableRow] | None = None  # table only

    @classmethod
    def from_dict(cls, d):
        rows = d.get("rows")
        if rows is not None:
            rows = [TableRow(**r) for r in rows]
        return cls(**{**d, "rows": rows})


@dataclass
class Document:
    doc_id: str
    source: str
    source_version: str
    lang: str
    title: str
    section_path: list[str]
    url: str | None = None
    blocks: list[Block] = field(default_factory=list)
    # filled by render.render_document()
    text: str = ""
    spans: list[dict] = field(default_factory=list)
    # filled by enrich
    versions: list[str] = field(default_factory=list)
    entity_type: str = "unknown"
    entity_name: str | None = None
    aliases: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        blocks = [Block.from_dict(b) for b in d.get("blocks", [])]
        return cls(**{**d, "blocks": blocks})
