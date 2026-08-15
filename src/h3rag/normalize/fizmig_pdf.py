"""FizMiG PDF -> one Document per bookmark (table of contents) entry.

The PDF bookmarks carry the exact (page, y) where each section heading sits, so
a page can be cut between two sections precisely. Each TOC entry owns the
content from its heading to the next entry's heading; entries with no content
of their own (a chapter title followed directly by its first section) are
dropped. Tables split by a page break are stitched back together.
"""
import argparse
import bisect
import re
import sys
from dataclasses import dataclass

import pymupdf

from h3rag.normalize.fizmig_glossary import glossary_table, parse_glossary
from h3rag.normalize.words import unhyphenate, vocabulary
from h3rag.normalize.pdf_layout import PageSettings, parse_page
from h3rag.normalize.render import render_document
from h3rag.normalize.schema import Block, Document, TableRow
from h3rag.normalize.tables import build_table

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}
Y_TOLERANCE = 4.0  # an element whose top is this close above a heading still belongs to it


@dataclass
class TocNode:
    index: int
    level: int
    title: str
    page: int  # 1-based
    y: float
    number: str  # "3.1" for numbered entries, inherited for unnumbered ones
    path: list[str]
    doc_id: str = ""
    skip: bool = False


def section_number(level, title, parent_number):
    if level == 1:
        roman = title.split()[0]
        return str(ROMAN[roman]) if roman in ROMAN else parent_number
    m = re.match(r"^(\d+(?:\.\d+)*)\s", title)
    return m.group(1) if m else parent_number


def slug(title):
    title = re.sub(r"^\d+(?:\.\d+)*\s+", "", title).strip(" .:")
    return re.sub(r"\s+", "_", title)


def read_toc(doc, skip_titles):
    nodes, stack, used_ids = [], [], set()
    for i, (level, title, page, dest) in enumerate(doc.get_toc(simple=False)):
        title = re.sub(r"\s+", " ", title).strip()
        to = dest.get("to")
        y = float(to.y) if to is not None else 0.0
        stack = stack[: level - 1]
        parent = stack[-1] if stack else None
        number = section_number(level, title, parent.number if parent else "")
        node = TocNode(i, level, title, page, y, number, [n.title for n in stack] + [title])
        node.skip = title in skip_titles or (parent is not None and parent.skip)
        # "1.4 Удача" carries its own number; "11. АРЕНА" is just an ordinal in the title
        own_number = level == 1 or re.match(r"^\d+(?:\.\d+)+\s", title)
        base = "fizmig:" + (number if own_number else number + "/" + slug(title))
        doc_id, k = base, 2
        while doc_id in used_ids:
            doc_id, k = f"{base}~{k}", k + 1
        used_ids.add(doc_id)
        node.doc_id = doc_id
        nodes.append(node)
        stack.append(node)
    return nodes


class SectionIndex:
    """Find the TOC node that owns a point (page, y)."""

    def __init__(self, nodes):
        self.nodes = sorted(nodes, key=lambda n: (n.page, n.y))
        self.keys = [(n.page, n.y) for n in self.nodes]

    def find(self, page, y):
        i = bisect.bisect_right(self.keys, (page, y + Y_TOLERANCE)) - 1
        return self.nodes[i] if i >= 0 else None


def _continue_table(prev_block, prev_el, el):
    """Append a table fragment that a page break split off from prev_block."""
    if el.table.had_header and el.table.columns != prev_block.columns:
        return False
    prev = prev_el.table
    cont = build_table(el.table_cells, leaves=prev.leaves)
    if cont.fake:
        return False
    for row in cont.rows:
        full = [""] * len(prev.leaves)
        for value, leaf_i in zip(row.cells, cont.keep):
            full[leaf_i] = value
        cells = [full[i] for i in prev.keep]
        if any(cells):
            prev_block.rows.append(TableRow(cells=cells, versions=row.versions))
    return True


def split_title(blocks, title):
    """A section title set in body font sticks to the first paragraph: cut it off."""
    if not blocks or blocks[0].type != "paragraph":
        return blocks
    first = blocks[0]
    if first.text == title:
        return [Block("heading", title, first.page, level=3)] + blocks[1:]
    if not first.text.startswith(title):
        return blocks
    heading = Block("heading", title, first.page, level=3)
    rest = Block(first.type, first.text[len(title):].strip(), first.page, first.versions)
    return [heading, rest] + blocks[1:]


def node_pages(nodes, node, page_count):
    """Pages covered by a node: up to the next entry of the same or higher level."""
    later = [n for n in nodes if n.index > node.index and n.level <= node.level]
    end = later[0].page if later else page_count
    return range(node.page, end + 1)


def parse_pdf(path, settings, source_version, skip_titles=(), pages=None, glossary_number=None):
    """Parse the PDF (or only `pages`) into rendered Documents.

    Returns (documents, glossary_entries). The glossary section is parsed by its
    own parser: its tables are replaced, its surrounding prose is kept.
    """
    pdf = pymupdf.open(path)
    nodes = read_toc(pdf, set(skip_titles))
    index = SectionIndex(nodes)
    glossary = next((n for n in nodes if n.number == glossary_number and n.level == 2), None)
    blocks = {n.index: [] for n in nodes}
    last = {}  # node index -> (page, Element) of the last element added

    page_numbers = list(pages or range(1, pdf.page_count + 1))
    for page_no in page_numbers:
        first_on_page = set()
        for el in parse_page(pdf[page_no - 1], page_no, settings):
            node = index.find(page_no, el.y)
            if node is None or node.skip:
                continue
            node_blocks = blocks[node.index]
            prev = last.get(node.index)
            is_first = node.index not in first_on_page
            first_on_page.add(node.index)
            if (el.table is not None and is_first and prev is not None and prev[0] == page_no - 1
                    and prev[1].table is not None and node_blocks and node_blocks[-1] is prev[1].block
                    and _continue_table(node_blocks[-1], prev[1], el)):
                last[node.index] = (page_no, prev[1])
                continue
            node_blocks.append(el.block)
            last[node.index] = (page_no, el)

    # the book's vocabulary (without the glossary, whose cells are the broken ones)
    region = [n for n in nodes if glossary is not None and n.path[: len(glossary.path)] == glossary.path]
    region_ids = {n.index for n in region}
    texts = [b.text for n in nodes if n.index not in region_ids for b in blocks[n.index]]
    texts += [c for n in nodes if n.index not in region_ids
              for b in blocks[n.index] if b.rows for r in b.rows for c in r.cells]
    vocab = vocabulary(texts)
    for n in nodes:  # narrow table cells: "Заклинатель-ница" -> "Заклинательница"
        for b in blocks[n.index]:
            if b.type == "table":
                b.columns = [unhyphenate(c, vocab) for c in b.columns or []]
                for r in b.rows or []:
                    r.cells = [unhyphenate(c, vocab) for c in r.cells]

    entries = []
    if glossary is not None:
        gl_pages = [p for p in node_pages(nodes, glossary, pdf.page_count) if p in page_numbers]
        if gl_pages:
            entries = parse_glossary(pdf, gl_pages, settings, vocab)
            by_title = {n.title.lower(): n for n in region if n is not glossary}
            per_node = {n.index: [] for n in region}
            for e in entries:
                owner = by_title.get((e["category"] or "").lower(), glossary)
                per_node[owner.index].append(e)
            categories = {(e["category"] or "").lower() for e in entries}
            for n in region:
                # keep the prose around the table; the raw 14-column tables are replaced
                prose = [b for b in blocks[n.index] if b.type in ("paragraph", "footnote", "box")
                         and b.text.lower() not in categories]
                table = [glossary_table(per_node[n.index])] if per_node[n.index] else []
                blocks[n.index] = [Block("heading", n.title, n.page, level=3)] + prose + table

    docs = []
    for node in nodes:
        node_blocks = split_title(blocks[node.index], node.title)
        if node.skip or not node_blocks:
            continue
        if all(b.type == "heading" for b in node_blocks):
            continue  # a title with no content of its own
        d = Document(
            doc_id=node.doc_id,
            source="fizmig",
            source_version=source_version,
            lang="ru",
            title=node.title,
            section_path=node.path,
            url=None,
            blocks=node_blocks,
        )
        docs.append(render_document(d))
    return docs, entries


def settings_from_config(cfg):
    return PageSettings(
        icon_kinds=dict(cfg["icons"]),
        box_kinds={tuple(round(c, 2) for c in b["rgb"]): b["version"] for b in cfg["boxes"]},
        noise=[re.compile(p) for p in cfg.get("noise", [])],
    )


def parse_page_list(spec):
    pages = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        pages += list(range(int(a), int(b or a) + 1))
    return pages


def main():
    from h3rag.config import load_config

    parser = argparse.ArgumentParser(description="Debug view of FizMiG PDF parsing")
    parser.add_argument("--pages", required=True, help="e.g. 53,169-171")
    parser.add_argument("--chars", type=int, default=3000)
    args = parser.parse_args()
    cfg = load_config("configs/normalize.yaml")["fizmig"]
    docs, entries = parse_pdf(cfg["pdf"], settings_from_config(cfg), cfg["source_version"],
                              cfg.get("skip_titles", []), parse_page_list(args.pages), cfg.get("glossary_section"))
    sys.stdout.reconfigure(encoding="utf-8")
    for d in docs:
        print("=" * 100)
        print(d.doc_id, "|", " > ".join(d.section_path), "| blocks:", [b.type for b in d.blocks][:30])
        print(d.text[: args.chars])
    if entries:
        print("glossary entries:", len(entries))


if __name__ == "__main__":
    main()
