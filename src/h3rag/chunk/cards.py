"""Entity cards: one chunk per registry entity with every name it goes by.

A card puts together the canonical name, the English name and the aliases (old
translations from the glossary), the type and versions, the entity's main
table row from FizMiG (with column names, like a row chunk) and the start of
its HotA documentation page. Its job is the exact-name lookup: a question that
says "Стрекоза" or "Medal of Vulnerability" lands on the entity no matter which
name the rest of the corpus uses. `sources` lists every place the card's text
comes from, so golden quotes in those rows and pages map to the card too.

With `links`, a card whose main row names other entities in its cells (its
`refs`: a hero's specialty, starting spell and skills) gets a second chunk,
`card_links`, with the main rows of those entities: one hop of the question
("the creatures of Henrietta's specialty") is joined in advance. With `rules`
, a cell also brings the rule of what it names, from the document the
config gives for that column and type: "+1 to the speed" of a creature specialty
lives in a section on specialists, not in the creature's row.
"""
import dataclasses
import re
from functools import lru_cache

from h3rag.chunk.records import breadcrumbs, make_record
from h3rag.chunk.structured import column_groups, column_names, row_text

TYPE_NAMES = {
    "creature": "существо", "artifact": "артефакт", "hero": "герой", "spell": "заклинание",
    "skill": "вторичный навык", "map_object": "объект на карте", "building": "строение",
    "creature_ability": "способность существ", "hero_class": "класс героя", "terrain": "тип земли",
    "town": "город", "resource": "ресурс", "mechanic": "механика", "interface": "интерфейс",
}
# where the main row of an entity lives, by type (first match wins)
MAIN_ROWS = {
    "creature": ("fizmig:3.1/",), "artifact": ("fizmig:4.1",), "spell": ("fizmig:2.1/",),
    "hero": ("fizmig:1.2/",), "skill": ("fizmig:1.6",), "building": ("fizmig:6.1/",),
    "map_object": ("fizmig:5.1/Сводная_таблица_объектов",),
}
GLOSSARY = "fizmig:10.5"
MAX_ALIASES = 15


def _norm(name):
    return re.sub(r"[^a-zа-я0-9]", "", (name or "").lower().replace("ё", "е"))


def names_of(entity):
    """Canonical name, English name, then aliases worth matching (no notes, no duplicates)."""
    seen, out = set(), []
    for n in [entity["name"], entity.get("en")] + list(entity.get("aliases") or []):
        n = (n or "").strip()
        if not n or n.startswith("(") or len(re.findall(r"[A-Za-zА-Яа-яЁё]", n)) < 2:
            continue
        if _norm(n) in seen:
            continue
        seen.add(_norm(n))
        out.append(n)
    return out[:MAX_ALIASES + 2]


def hota_excerpt(doc, max_chars):
    """(start, end) of the page text after its title, cut at a line end near max_chars."""
    text = doc["text"]
    first = next((s for s in doc["spans"] if s["type"] != "heading"), None)
    if first is None:
        return None
    start = first["start"]
    end = min(len(text), start + max_chars)
    if end < len(text):
        cut = text.rfind("\n", start, end)
        end = cut if cut > start + max_chars // 3 else end
    return start, end


def title_of(entity):
    return entity["name"] + (f" ({entity['en']})" if entity.get("en") and entity["en"] != entity["name"] else "")


def render_row(unit, row, cfg):
    names = column_names(unit.columns) if unit.columns else None
    groups = column_groups(unit.columns) if unit.columns and cfg.get("group_labels") else None
    return row_text(unit, row, names, groups)


def main_row(entity, linked):
    """(doc, unit, row): the entity's row in the home table of its type, else any linked row outside the glossary."""
    prefixes = MAIN_ROWS.get(entity["type"], ())
    main = next((x for p in prefixes for x in linked if x[0]["doc_id"].startswith(p)), None)
    return main or next((x for x in linked if not x[0]["doc_id"].startswith(GLOSSARY)), None)


def upgrade_row(unit, row):
    """The upgraded creature: the next row of a creature table with the same level ("Ур")."""
    leaves = [c.split(" / ")[-1].strip() for c in unit.columns or []]
    at = next((i for i, r in enumerate(unit.rows) if r is row), None)
    if "Ур" not in leaves or at is None or at + 1 >= len(unit.rows):
        return None
    level, nxt = leaves.index("Ур"), unit.rows[at + 1]
    same = level < min(len(row.cells), len(nxt.cells)) and nxt.cells[level].strip() == row.cells[level].strip()
    return nxt if same and (nxt.entity or "").startswith("creature:") else None


_STEMMERS = {}


def _stem(word):
    import snowballstemmer
    lang = "russian" if re.search(r"[а-я]", word) else "english"
    if lang not in _STEMMERS:
        _STEMMERS[lang] = snowballstemmer.stemmer(lang)
    return _STEMMERS[lang].stemWord(word)


@lru_cache(maxsize=None)
def _stemmed(text):
    words = re.findall(r"[A-Za-zА-Яа-яЁё]+", text)
    return words, [_stem(w.lower().replace("ё", "е")) for w in words]


def names_in(text, name):
    """Whether a name stands in a text in some case, capitalized: "Хаарта Лича" for "Хаарт Лич"."""
    words, stems = _stemmed(text)
    parts = _stemmed(name)[1]
    return bool(parts) and any(stems[i:i + len(parts)] == parts and words[i][:1].isupper()
                               for i in range(len(stems) - len(parts) + 1))


def _fill(units, limit):
    """[(text, start, end)]: whole blocks while they fit into `limit` chars; the first one at least, cut."""
    out, total = [], 0
    for u in units:
        if out and total + len(u.text) > limit:
            break
        text = u.text if out or len(u.text) <= limit else u.text[:u.text.rfind(" ", 0, limit)]
        out.append((text, u.start, u.start + len(text)))
        total += len(text)
    return out


def _title(unit, cfg):
    """A short block without numbers ("Стена огня Луна", "[HotA] Ускорение") opens an entry."""
    text = re.sub(r"^\[(SoD|HotA)\]\s*", "", unit.text.strip())
    return len(text) <= cfg.get("title_chars", 60) and not re.search(r"\d", text)


def rule_of(entity, doc, units, cfg):
    """(lines, sources): what a document on a kind of specialists says about the entity's specialty.

    The general rule first: the document's prose before its first table, whole
    blocks up to `rule_chars`. Then where the document names the entity: its row
    in a table, in the column `rule_names` (with the table's caption, the block
    before it: "...не дают профильным существам +1 к скорости"), or its entries
    in the prose: a short title block with the blocks after it, or a note. The
    entity's own name is tried before its aliases (Риланд's alias is Роланд).
    Every block keeps a line of its own: a "[SoD]" box stays a block the version
    cut can take out whole (h3rag.generate.versions). With
    `rule_named`, nothing for an entity the document does not name anywhere: a
    specialty linked by an alias is not of this kind (Сэр Мюллих's "Скорость" is
    an alias of the spell Ускорение, and the rule of spell specialists is not his).
    """
    names = [n for n in names_of(entity) if re.search(r"[А-Яа-яЁё]", n)]
    names = list(dict.fromkeys(re.sub(r"\s*\([^)]*\)", "", n).strip() for n in names))
    if cfg.get("rule_named") and not any(names_in(doc["text"], name) for name in names):
        return [], []
    first = next((i for i, u in enumerate(units) if u.kind == "table"), len(units))
    general = _fill([u for u in units[:first] if u.kind != "heading"], cfg.get("rule_chars", 700))
    where = lambda u: doc["title"] + (f", стр. {u.page}" if u.page else "")  # noqa: E731
    lines = [f"Правило — {where(units[0])}:"] + [t for t, _, _ in general] if general else []
    sources = [(doc["doc_id"], s, e) for _, s, e in general]
    for name in names:
        found = _row_naming(units, name, cfg) or _notes_naming(units[first:], name, cfg)
        if found:
            parts = [(t, sp) for t, sp in zip(*found) if (doc["doc_id"], sp[0], sp[1]) not in sources]  # a caption once
            lines += [f"{title_of(entity)} — {where(parts[0][1][2])}:"] + [t for t, _ in parts]
            sources += [(doc["doc_id"], s, e) for _, (s, e, _) in parts]
            break
    return lines, sources


def _row_naming(units, name, cfg):
    """(texts, [(start, end, unit)]): the first table row whose names cell names `name`, after its table's caption."""
    columns, head = None, None
    for i, u in enumerate(units):
        if u.kind != "table":
            continue
        if u.columns:
            columns, head = u.columns, i
        leaves = [c.split(" / ")[-1].strip() for c in columns or []]
        at = leaves.index(cfg["rule_names"]) if cfg.get("rule_names") in leaves else None
        row = next((r for r in u.rows if at is not None and at < len(r.cells) and names_in(r.cells[at], name)), None)
        if row is None:
            continue
        texts, spans = [], []
        caption = units[head - 1] if head and units[head - 1].kind in ("paragraph", "box") else None
        if caption:
            texts.append(caption.text)
            spans.append((caption.start, caption.end, caption))
        # a table without a header continues the one before it; whole column names: "Атака / Защита" is one column
        named = dataclasses.replace(u, columns=columns)
        texts.append(row_text(named, row, columns)[:cfg.get("rule_chars", 700)])
        spans.append((row.start, row.end, u))
        return texts, spans
    return None


def _notes_naming(units, name, cfg):
    """(texts, [(start, end, unit)]): the prose entries that name `name`, up to `rule_chars`."""
    picked = []
    for i, u in enumerate(units):
        if u.kind not in ("paragraph", "box", "footnote") or not names_in(u.text, name):
            continue
        entry = [u]
        if _title(u, cfg):  # an entry: the title and its blocks up to the next title
            for nxt in units[i + 1:]:
                if nxt.kind not in ("paragraph", "box", "footnote") or _title(nxt, cfg):
                    break
                entry.append(nxt)
        picked += [x for x in entry if x not in picked]
    if not picked:
        return None
    filled = _fill(picked, cfg.get("rule_chars", 700))
    by_start = {u.start: u for u in picked}
    return [t for t, _, _ in filled], [(s, e, by_start[s]) for _, s, e in filled]


def links_of(entity, main, by_id, mains, cfg, rules=None):
    """[(suffix, lines, sources), ...]: what the reference cells of an entity's main row point to.

    A hero's specialty, starting spell and skills, each with its own main row (a
    creature also with its upgrade): "the speed of the creatures of Henrietta's
    specialty" needs the Halfling's row, and no word of the question names it.
    One chunk for all the cells, or with `link_split` one chunk per cell, so long
    skill rows do not drown the specialty. Every chunk also quotes the main row.
    `rules`: {column: {type: (doc, units)}}, where the rule of what a cell names is;
    with `rule_card` the rule is a chunk of its own (#rule) and the link card stays
    as it was: in the card the rule doubles it, and a question on the rows no
    longer finds it.
    """
    doc, unit, row = main
    leaves = [c.split(" / ")[-1].strip() for c in unit.columns or []]
    own = (doc["doc_id"], row.start, row.end)
    groups, ruled, seen = [], [], set()
    for column, ids in row.refs.items():
        cell = row.cells[leaves.index(column)].strip() if column in leaves else ""
        lines, sources = [], []
        for ref_id in ids:
            if ref_id not in by_id or ref_id not in mains or ref_id in seen:
                continue  # a specialty that is also the starting spell is listed once
            seen.add(ref_id)
            rdoc, runit, rrow = mains[ref_id]
            refs = [rrow]
            if by_id[ref_id]["type"] == "creature" and upgrade_row(runit, rrow):
                refs.append(upgrade_row(runit, rrow))
            for r in refs:
                name = title_of(by_id[r.entity]) if r.entity in by_id else r.cells[0]
                lines.append(f"{name} — {rdoc['title']}: {render_row(runit, r, cfg)[:cfg.get('link_chars', 400)]}")
                sources.append((rdoc["doc_id"], r.start, r.end))
        by_type = (rules or {}).get(column, {})
        rule_lines, rule_sources = [], []
        for etype in dict.fromkeys(by_id[i]["type"] for i in ids if i in by_id and by_id[i]["type"] in by_type):
            more_lines, more_sources = rule_of(entity, *by_type[etype], cfg)
            rule_lines += more_lines
            rule_sources += more_sources
        if cfg.get("rule_card"):
            if rule_sources:
                ruled.append((column, cell, rule_lines, rule_sources))
        else:
            lines += rule_lines
            sources += rule_sources
        if sources:
            groups.append((column, cell, lines, sources))
    out = []
    if groups and cfg.get("link_split"):
        out = [(f"#links{i}", [f"{title_of(entity)} — {column}: {cell}"] + lines, [own] + sources)
               for i, (column, cell, lines, sources) in enumerate(groups)]
    elif groups:
        lines = [f"{title_of(entity)} — {', '.join(g[0] for g in groups)}"]
        for column, cell, rows, _ in groups:
            lines += [f"{column}: {cell}"] + rows
        out = [("#links", lines, [own] + [s for g in groups for s in g[3]])]
    for i, (column, cell, lines, sources) in enumerate(ruled):
        out.append((f"#rule{i or ''}", [f"{title_of(entity)} — {column}: {cell}"] + lines, [own] + sources))
    return out


def build_cards(docs, units_by_doc, entities, cfg):
    """Card chunks for every entity that has a source: a linked table row or a HotA page.

    With `links`, an entity whose main row names other entities (a hero's
    specialty, spell, skills) also gets a `card_links` chunk with their rows; with
    `rules` and `rule_card`, a `card_rule` chunk with the rule of its specialty.
    """
    rows_by_entity = {}
    for doc in docs:
        for unit in units_by_doc.get(doc["doc_id"], []):
            if unit.kind != "table":
                continue
            for row in unit.rows:
                if row.entity:
                    rows_by_entity.setdefault(row.entity, []).append((doc, unit, row))
    pages = {}
    for doc in docs:
        if doc["source"] == "hota_doc" and doc["lang"] == "ru" and doc.get("entity_name"):
            pages.setdefault((doc["entity_type"], _norm(doc["entity_name"])), doc)
    by_id = {e["id"]: e for e in entities}
    mains = {e["id"]: m for e in entities if (m := main_row(e, rows_by_entity.get(e["id"], [])))}
    for etype, prefixes in MAIN_ROWS.items():
        # MAIN_ROWS names FizMiG sections by number: in another edition of the book the rows may sit elsewhere, and
        # every card of the type would quote some other row, or none, without a word
        linked = [e["id"] for e in entities if e["type"] == etype and rows_by_entity.get(e["id"])]
        if linked and not any(i in mains and mains[i][0]["doc_id"].startswith(prefixes) for i in linked):
            raise ValueError(f"cards: none of the {len(linked)} entities of type {etype} with a table row has it "
                             f"under {', '.join(prefixes)}: check MAIN_ROWS in h3rag/chunk/cards.py")
    docs_by_id = {d["doc_id"]: d for d in docs}
    rules = {column: {etype: (docs_by_id[doc_id], units_by_doc[doc_id]) for etype, doc_id in by_type.items()}
             for column, by_type in (cfg.get("rules") or {}).items()}

    cards = []
    for entity in entities:
        linked = rows_by_entity.get(entity["id"], [])
        main = mains.get(entity["id"])
        glossary = next((x for x in linked if x[0]["doc_id"].startswith(GLOSSARY)), None)
        page = pages.get((entity["type"], _norm(entity["name"])))
        if not (main or glossary or page):
            continue

        names = names_of(entity)
        lines = [title_of(entity), f"{TYPE_NAMES.get(entity['type'], entity['type'])}; версии: {', '.join(entity['versions'])}"]
        others = [n for n in names if n not in (entity["name"], entity.get("en"))]
        if others:
            lines.append("Другие названия: " + "; ".join(others))
        sources, page_no = [], None
        if main:
            doc, unit, row = main
            lines.append(f"{breadcrumbs(doc)}: {render_row(unit, row, cfg)}")
            sources.append((doc["doc_id"], row.start, row.end))
            page_no = unit.page
        if glossary:
            doc, unit, row = glossary
            sources.append((doc["doc_id"], row.start, row.end))
            page_no = page_no or unit.page
        if page:
            span = hota_excerpt(page, cfg.get("hota_chars", 600))
            if span:
                lines.append("HotA: " + page["text"][span[0]:span[1]])
                sources.append((page["doc_id"], *span))

        card_doc = {
            "doc_id": "card:" + entity["id"], "source": "card", "source_version": "", "lang": "ru",
            "title": entity["name"], "section_path": ["Карточки сущностей", TYPE_NAMES.get(entity["type"], "")],
            "url": None, "entity_type": entity["type"], "entity_name": entity["name"], "aliases": names,
        }
        cards.append(make_record(card_doc, card_doc["doc_id"], "card", "\n".join(lines), sources, page_no,
                                 entity["versions"], entity=entity["id"]))
        links = links_of(entity, main, by_id, mains, cfg, rules) if cfg.get("links") and main and main[2].refs else []
        for suffix, link_lines, link_sources in links:
            kind = "card_rule" if suffix.startswith("#rule") else "card_links"
            cards.append(make_record(card_doc, card_doc["doc_id"] + suffix, kind, "\n".join(link_lines),
                                     link_sources, page_no, entity["versions"], parent_id=card_doc["doc_id"],
                                     entity=entity["id"]))
    return cards
