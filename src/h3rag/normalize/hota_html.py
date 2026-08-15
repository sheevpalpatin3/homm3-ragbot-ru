"""HotA documentation (one long HTML page per language) -> Documents.

The page is a flat sequence of h2-h5 headings and content. Headings carry ids
that are paths ("cove/units/haspid"), and each heading owns the content up to
the next heading. The Russian page has the same structure with Russian ids, so
the two languages are aligned by heading order and share the English id path:
hota_doc:en:cove/units/haspid and hota_doc:ru:cove/units/haspid.
"""
import re

from bs4 import BeautifulSoup, NavigableString, Tag

from h3rag.normalize.render import render_document
from h3rag.normalize.schema import Block, Document, TableRow

HEADINGS = ("h2", "h3", "h4", "h5")


def inline_text(el):
    """Text of an inline fragment; <br> becomes a space, whitespace is collapsed."""
    if isinstance(el, NavigableString):
        return str(el)
    parts = []
    for child in el.children:
        if isinstance(child, Tag) and child.name == "br":
            parts.append(" ")
        elif isinstance(child, Tag) and child.name in ("ul", "ol"):
            continue  # nested lists are rendered separately
        else:
            parts.append(inline_text(child))
    return "".join(parts)


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def list_lines(ul, depth=0):
    lines = []
    for li in ul.find_all("li", recursive=False):
        text = clean(inline_text(li))
        if text:
            lines.append("  " * depth + "- " + text)
        for sub in li.find_all(["ul", "ol"], recursive=False):
            lines += list_lines(sub, depth + 1)
    return lines


def table_block(table):
    rows = []
    for tr in table.find_all("tr"):
        cells = [clean(inline_text(c)) for c in tr.find_all(["td", "th"])]
        if any(cells):
            rows.append(cells)
    if not rows:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header = table.find("th") is not None
    columns = rows[0] if header else None
    body = rows[1:] if header else rows
    return Block("table", columns=columns, rows=[TableRow(cells=r) for r in body])


def content_blocks(nodes):
    """Blocks for the content elements between two headings."""
    blocks = []
    for el in nodes:
        if isinstance(el, NavigableString):
            text = clean(str(el))
            if text:
                blocks.append(Block("paragraph", text))
            continue
        if el.name in ("ul", "ol"):
            lines = list_lines(el)
            if lines:
                blocks.append(Block("paragraph", "\n".join(lines)))
        elif el.name == "table":
            tb = table_block(el)
            if tb:
                blocks.append(tb)
        elif el.name in ("p", "blockquote", "h6"):
            text = clean(inline_text(el))
            if text:
                blocks.append(Block("paragraph", text))
        elif el.name in ("div", "section", "figure"):
            blocks += content_blocks(list(el.children))
        # img, script, etc. carry no text we can use
    return blocks


def sections(html):
    """[(level, id, title, [Block])] in document order."""
    soup = BeautifulSoup(html, "lxml")
    root = soup.find("article") or soup.find("main") or soup.body
    heads = root.find_all(HEADINGS)
    out = []
    for h in heads:
        nodes = []
        for sib in h.next_siblings:
            if isinstance(sib, Tag) and sib.name in HEADINGS:
                break
            nodes.append(sib)
        level = HEADINGS.index(h.name) + 1
        title = clean(h.get_text(" "))
        out.append((level, h.get("id") or "", title, content_blocks(nodes)))
    return out


def build_documents(page_html, page_url, lang, en_ids, version):
    """Documents of one language; `en_ids` aligns ids to the English page by order."""
    secs = sections(page_html)
    if len(secs) != len(en_ids):
        raise ValueError(f"{lang}: {len(secs)} headings, English page has {len(en_ids)}")
    docs, stack = [], []
    for (level, own_id, title, blocks), en_id in zip(secs, en_ids):
        stack = [s for s in stack if s[0] < level] + [(level, title)]
        if not blocks:
            continue  # a heading followed directly by a sub-heading
        heading = Block("heading", title, level=level)
        d = Document(
            doc_id=f"hota_doc:{lang}:{en_id}",
            source="hota_doc",
            source_version=version,
            lang=lang,
            title=title,
            section_path=[t for _, t in stack],
            url=f"{page_url}#{own_id}" if own_id else page_url,
            blocks=[heading] + blocks,
        )
        docs.append(render_document(d))
    return docs


def parse_pages(en_record, ru_record):
    """Both language pages -> Documents. The version is the fetch date."""
    en_ids = [s[1] for s in sections(en_record["raw"])]
    docs = []
    for rec in (en_record, ru_record):
        version = rec["fetched_at"][:10]
        docs += build_documents(rec["raw"], rec["url"], rec["lang"], en_ids, version)
    return docs
