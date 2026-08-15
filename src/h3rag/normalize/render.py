"""Render a Document's blocks into its canonical text and character spans.

The rendered text is what gets chunked, embedded and quoted as evidence, so the
rules here are deliberately simple and deterministic: blocks are separated by a
blank line, version marks become a "[SoD] " / "[HotA] " prefix, tables become
Markdown tables (an LLM reads them well, and the row structure survives).
"""
from h3rag.normalize.schema import Block, Document

BLOCK_SEP = "\n\n"


def version_prefix(versions):
    return "".join("[" + v + "] " for v in versions)


def _cell(s):
    return s.replace("|", "/").replace("\n", " ").strip()


def table_has_header(block: Block) -> bool:
    return bool(block.columns) and any(c.strip() for c in block.columns)


def table_header_lines(block: Block) -> list[str]:
    if not table_has_header(block):
        return []
    return ["| " + " | ".join(_cell(c) for c in block.columns) + " |", "|" + "---|" * len(block.columns)]


def table_row_line(block: Block, row) -> str:
    """One table row as one line of text; the chunker finds rows by these lines."""
    if table_has_header(block):
        return "| " + " | ".join(_cell(c) for c in row.cells) + " |"
    return " | ".join(_cell(c) for c in row.cells if _cell(c))


def render_table(block: Block) -> str:
    rows = [table_row_line(block, row) for row in block.rows or []]
    return "\n".join(table_header_lines(block) + rows)


def render_block(block: Block) -> str:
    if block.type == "table":
        return render_table(block)
    return version_prefix(block.versions) + block.text


def render_document(doc: Document) -> Document:
    parts, spans, pos = [], [], 0
    for block in doc.blocks:
        txt = render_block(block).strip()
        if not txt:
            continue
        if parts:
            pos += len(BLOCK_SEP)
        spans.append({
            "start": pos,
            "end": pos + len(txt),
            "type": block.type,
            "page": block.page,
            "versions": list(block.versions),
        })
        parts.append(txt)
        pos += len(txt)
    doc.text = BLOCK_SEP.join(parts)
    doc.spans = spans
    return doc
