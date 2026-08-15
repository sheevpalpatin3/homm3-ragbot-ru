"""FizMiG section 10.5: the English -> Russian terminology table.

43 landscape pages: the English original, then the name used by every Russian
localization (Buka, Наша Марка, Фаргус, ..., HotA). It is both content (people
ask "как X называется в переводе Буки") and the best alias source we have, so it
gets its own parser. Narrow cells break words mid-word ("Преисподня" + "я");
those fragments are glued back using the vocabulary of the whole book.
"""
import re

import pymupdf

from h3rag.normalize.pdf_layout import find_icons, table_cells, text_blocks
from h3rag.normalize.schema import Block, TableRow
from h3rag.normalize.tables import build_table, leaf_columns
from h3rag.normalize.words import glue_broken_words

EN_COLUMN_MAX_X = 60.0  # the English column starts at the left edge


def _is_category(row):
    filled = [c for c in row if c.text]
    if len(filled) != 1:
        return None
    text = filled[0].text.strip()
    letters = [ch for ch in text if ch.isalpha()]
    if filled[0].bold and len(letters) >= 3 and all(ch.isupper() for ch in letters):
        return text
    return None


def _header_count(rows):
    for i, row in enumerate(rows):
        if i == 0:
            continue
        if _is_category(row) or any(c.text and c.x0 < EN_COLUMN_MAX_X for c in row):
            return i
    return len(rows)


def split_variants(cell):
    """'Караулка -> / Сторожевая' -> ['Караулка', 'Сторожевая'] ("->" marks a rename)."""
    return [p.strip(" .;") for p in re.split(r"\s*(?:/|-\s*>)\s*", cell)]


def _variants(cells, skip):
    seen, out = set(), []
    for i, cell in enumerate(cells):
        if i in skip:
            continue
        for part in split_variants(cell):
            if not part or part in ("-", "–") or part.lower() in seen:
                continue
            seen.add(part.lower())
            out.append(part)
    return out


def parse_glossary(pdf, pages, settings, vocab):
    """Return (entries, blocks) for the glossary pages."""
    entries, category = [], None
    for page_no in pages:
        page = pdf[page_no - 1]
        blocks = text_blocks(page.get_text("dict"), page.rect.height, settings)
        spans = [s for b in blocks for line in b for s in line.spans]
        icons = find_icons(page, settings.icon_kinds)
        for t in page.find_tables().tables:
            rect = pymupdf.Rect(t.bbox)
            inside = [s for s in spans if rect.contains((s.rect.tl + s.rect.br) / 2)]
            rows = table_cells(t, inside, icons)
            h = _header_count(rows)
            leaves = leaf_columns(rows[:h])
            if not leaves:
                continue
            hota_leaf = next((i for i, l in enumerate(leaves) if "HotA" in l[2]), None)
            segment = []

            def flush(segment, category):
                if not segment:
                    return
                result = build_table(segment, leaves=leaves, header_rows=0)
                for row in result.rows:
                    full = [""] * len(leaves)
                    for value, leaf_i in zip(row.cells, result.keep):
                        full[leaf_i] = glue_broken_words(value, vocab)
                    en = full[0].strip()
                    if not en:
                        continue
                    hota = full[hota_leaf].strip() if hota_leaf is not None else ""
                    hota = next((v for v in split_variants(hota) if v and v not in ("-", "–")), "")
                    others = [v for i, v in enumerate(full) if i not in (0, hota_leaf) and v.strip(" -–")]
                    entries.append({
                        "en": en,
                        "category": category,
                        "hota": hota,
                        "variants": _variants(full, skip={0}),
                        # how many pre-HotA localizations name this term; 0 = it exists only in HotA
                        "older_translations": len(others),
                        "page": page_no,
                    })

            for row in rows[h:]:
                cat = _is_category(row)
                if cat:
                    flush(segment, category)
                    segment, category = [], cat
                else:
                    segment.append(row)
            flush(segment, category)
    return entries


def glossary_table(entries):
    """One table block for a list of glossary entries."""
    rows = []
    for e in entries:
        others = [v for v in e["variants"] if v.lower() != e["hota"].lower()]
        rows.append(TableRow(cells=[e["en"], e["hota"], "; ".join(others)]))
    return Block("table", "", entries[0]["page"],
                 columns=["Оригинал (eng)", "Перевод HotA", "Другие переводы"], rows=rows)
