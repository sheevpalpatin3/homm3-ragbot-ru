"""Structure-aware chunking: prose packed by blocks, tables as rows and/or whole.

Prose. A block (paragraph, box, footnote) is never cut while it fits under
`max_chars`; consecutive blocks are packed up to `target_chars`. A heading
starts a new chunk and is never left at the end of one. A block longer than
`max_chars` is split at line breaks (HotA lists; a sub-item gets its parent
item as a context line), then at sentence ends. `split_before` rules start a
chunk at a matching block (the 7.2 creature cards begin with "Уровень:"), and
`keep_together` packs such a group up to `max_chars`. With `split_on_version`
a block with a different version mark than the previous one starts a chunk,
so [SoD] / [HotA] boxes become chunks of their own version.

Tables. `rows`: every row is a chunk whose text pairs each value with its
column name ("Здоровье: 250"); with `row_format: key_first` the row opens with
its own key ("Архангел — Существа Замка") before the breadcrumbs. `full`: the
whole table is a chunk, cut into windows that repeat the header when it is
longer than `max_chars`. `both` writes both kinds. Options of `rows`:
`group_labels` names a header group once before its values ("Цена найма —
Золото: 3000; Ресурсы: 1 ртуть"); `lists` chunks a long table of short rows in
groups of rows (`table_rows`) instead of one chunk per row.

Every chunk starts with a breadcrumb line ("FizMiG › III АРМИЯ › …") that is
embedded with it but is not part of its `sources`.
"""
import re
from dataclasses import dataclass

from h3rag.chunk.records import breadcrumbs, make_record, pure_versions
from h3rag.chunk.units import PROSE_KINDS, document_units

SENTENCE_END = re.compile(r"(?<=[.!?…])\s+(?=[«\"(\[•–—-]?[A-ZА-ЯЁ0-9])")
TABLE_MODES = ("rows", "full", "both")
CAPTION_MAX = 300  # a short paragraph ending with ":" right before a table is its caption


@dataclass
class Atom:
    """A piece of prose that packing never cuts: a block, or a part of a long block."""
    kind: str
    start: int
    end: int
    versions: list
    page: int | None
    context: str | None = None  # parent list item of a HotA sub-item


# ----------------------------------------------------------------------------- prose

def split_unit(unit, max_chars):
    """A unit as atoms no longer than max_chars (one atom when it already fits)."""
    if unit.end - unit.start <= max_chars:
        return [Atom(unit.kind, unit.start, unit.end, unit.versions, unit.page)]
    pieces = _lines(unit.text) if "\n" in unit.text.strip() else [(0, len(unit.text), None)]
    atoms = []
    for s, e, context in pieces:
        for s2, e2 in _fit(unit.text, s, e, max_chars):
            atoms.append(Atom(unit.kind, unit.start + s2, unit.start + e2, unit.versions, unit.page, context))
    return atoms


def _lines(text):
    """(start, end, parent item) of every non-empty line."""
    out, parent, pos = [], None, 0
    for line in text.split("\n"):
        s, e = pos, pos + len(line)
        pos = e + 1
        stripped = line.strip()
        if not stripped:
            continue
        if line.startswith("- "):
            parent = stripped
            out.append((s, e, None))
        elif re.match(r"\s+- ", line) and parent:
            out.append((s, e, parent[:150]))
        else:
            out.append((s, e, None))
    return out


def _fit(text, s, e, max_chars):
    """text[s:e] as sentences (packing joins them again), a sentence over max_chars cut at a space."""
    if e - s <= max_chars:
        return [(s, e)]
    bounds = [s] + [m.end() for m in SENTENCE_END.finditer(text, s, e)] + [e]
    out = []
    for ps, pe in zip(bounds, bounds[1:]):
        pe = ps + len(text[ps:pe].rstrip())
        while pe - ps > max_chars:
            cut = text.rfind(" ", ps + 1, ps + max_chars)
            cut = cut if cut > ps else ps + max_chars
            out.append((ps, cut))
            ps = cut + 1 if text[cut:cut + 1] == " " else cut
        if pe > ps:
            out.append((ps, pe))
    return out


def _version_key(atom):
    return tuple(atom.versions)


def prose_groups(units, cfg, doc_id):
    """Split a run of prose units at forced boundaries: [(atoms, target_chars), ...]."""
    rules = [r for r in cfg.get("split_before", []) if doc_id.startswith(r["doc_prefix"])]
    groups, cur, target = [], [], cfg["target_chars"]

    def headings_only():
        return all(a.kind == "heading" for a in cur)

    for unit in units:
        new_target, boundary = cfg["target_chars"], False
        if unit.kind == "heading":
            boundary = True
        else:
            rule = next((r for r in rules if re.match(r["pattern"], unit.text.strip())), None)
            if rule:
                boundary = True
                if rule.get("keep_together"):
                    new_target = cfg["max_chars"]
            elif cfg.get("split_on_version"):
                body = [a for a in cur if a.kind != "heading"]
                if body and tuple(unit.versions) != _version_key(body[-1]):
                    boundary = True
        if boundary and cur and not headings_only():
            groups.append((cur, target))
            cur = []
        if boundary:
            target = new_target
        cur.extend(split_unit(unit, cfg["max_chars"]))
    if cur:
        groups.append((cur, target))
    return groups


def pack(atoms, target, min_chars, max_chars):
    """Greedy packing of atoms into chunks; a heading always takes the next atom along."""
    out, cur = [], []
    for a in atoms:
        if cur:
            size_with = a.end - cur[0].start
            small = cur[-1].end - cur[0].start < min_chars
            if (all(x.kind == "heading" for x in cur) or size_with <= target
                    or (small and size_with <= max_chars)):
                cur.append(a)
                continue
            out.append(cur)
        cur = [a]
    if cur:
        out.append(cur)
    if len(out) >= 2 and out[-1][-1].end - out[-1][0].start < min_chars \
            and out[-1][-1].end - out[-2][0].start <= max_chars:
        out[-2].extend(out.pop())  # a small tail joins the previous chunk
    return out


# ----------------------------------------------------------------------------- tables

def column_names(columns):
    """Readable names for a row's values: the last header line, or two when it is not enough.

    "Базовые параметры / Здоровье" -> "Здоровье"; "Базовые параметры / Урон / мин." -> "Урон мин."
    (a lower-case or very short leaf, or one repeated in the table, takes its parent).
    """
    paths = [[p.strip() for p in c.split(" / ")] for c in columns]
    leaves = [p[-1] for p in paths]
    names = []
    for path, leaf in zip(paths, leaves):
        if len(path) > 1 and (leaf[:1].islower() or len(leaf) <= 4 or leaves.count(leaf) > 1):
            leaf = path[-2] + " " + leaf
        names.append(leaf)
    return names


def column_groups(columns):
    """The top header group of every column: "Цена найма" for "Цена найма / Золото", None without one."""
    return [path[0].strip() if len(path) > 1 else None for path in (c.split(" / ") for c in columns)]


def row_text(unit, row, names, groups=None):
    """A row as "name: value; ...". With `groups`, a header group opens its values once:
    "Цена найма — Золото: 3000; Ресурсы: 1 ртуть" (the leaf names alone lose what the values are)."""
    if unit.columns is None:
        return " | ".join(c for c in row.cells if c.strip())
    parts, current = [], None
    for i, (name, cell) in enumerate(zip(names, row.cells)):
        if not cell.strip():
            continue
        group = groups[i] if groups else None
        label = f"{name}: {cell}"
        if group and group != current and group not in name:
            label = f"{group} — {label}"
        current = group
        parts.append(label)
    return "; ".join(parts)


def is_list(unit, cfg):
    """A long table of short rows (modifiers, rumours, name lists): its rows are chunked in groups.

    One row of such a table is a few words, and dozens of near-identical rows of
    one table crowd the top of the results; a group of rows is a list item's context.
    """
    if not cfg or len(unit.rows) < cfg["min_rows"]:
        return False
    lengths = sorted(len(" ".join(c for c in r.cells if c.strip())) for r in unit.rows)
    return lengths[len(lengths) // 2] < cfg["max_median_chars"]


def row_groups(rows_with_text, window_chars):
    """Consecutive (row, text) pairs packed into groups of up to window_chars of text."""
    groups, cur, size = [], [], 0
    for row, text in rows_with_text:
        if cur and size + len(text) > window_chars:
            groups.append(cur)
            cur, size = [], 0
        cur.append((row, text))
        size += len(text) + 1
    if cur:
        groups.append(cur)
    return groups


def table_windows(unit, max_chars):
    """[(rows), ...]: the whole table, or windows of rows that fit with the header."""
    header = unit.header[1] - unit.header[0] if unit.header else 0
    if unit.end - unit.start <= max_chars:
        return [unit.rows]
    windows, cur = [], []
    for row in unit.rows:
        if cur and header + 1 + (row.end - cur[0].start) > max_chars:
            windows.append(cur)
            cur = []
        cur.append(row)
    if cur:
        windows.append(cur)
    return windows


# ----------------------------------------------------------------------------- document

def chunk_document(doc, cfg):
    """All chunks of one normalized document under a `structured` variant config."""
    prose_cfg, table_cfg = cfg["prose"], cfg["tables"]
    mode = table_cfg["mode"]
    assert mode in TABLE_MODES, mode
    crumbs = breadcrumbs(doc) if prose_cfg.get("breadcrumbs", True) else ""
    text, doc_id, default = doc["text"], doc["doc_id"], doc.get("versions", [])
    out, counters = [], {"p": 0, "t": 0}

    def head(*lines):
        return "\n".join(x for x in (crumbs, *lines) if x)

    def emit_prose(run):
        if all(u.kind == "heading" for u in run):
            return
        for atoms, target in prose_groups(run, prose_cfg, doc_id):
            for part in pack(atoms, target, prose_cfg["min_chars"], prose_cfg["max_chars"]):
                start, end = part[0].start, part[-1].end
                context = part[0].context if part[0].context else None
                body = [a for a in part if a.kind != "heading"] or part
                out.append(make_record(
                    doc, f"{doc_id}#p{counters['p']}", "prose", head(context, text[start:end]),
                    [(doc_id, start, end)], part[0].page, pure_versions([a.versions for a in body], default)))
                counters["p"] += 1

    def emit_table(unit, caption):
        ti = counters["t"]
        counters["t"] += 1
        table_id = f"{doc_id}#t{ti}"
        names = column_names(unit.columns) if unit.columns else None
        groups = column_groups(unit.columns) if unit.columns and table_cfg.get("group_labels") else None
        if mode in ("rows", "both") and is_list(unit, table_cfg.get("lists")):
            texts = [(row, row_text(unit, row, names, groups)) for row in unit.rows]
            for gi, group in enumerate(row_groups([(r, t) for r, t in texts if t], table_cfg["lists"]["window_chars"])):
                rows = [r for r, _ in group]
                out.append(make_record(
                    doc, f"{table_id}:g{gi}", "table_rows", head(caption, "\n".join(t for _, t in group)),
                    [(doc_id, rows[0].start, rows[-1].end)], unit.page, pure_versions([r.versions for r in rows], default),
                    parent_id=table_id))
        elif mode in ("rows", "both"):
            for row in unit.rows:
                body = row_text(unit, row, names, groups)
                if not body:
                    continue
                if table_cfg.get("row_format") == "key_first":
                    # "Архангел — Существа Замка" on top: the row's own name leads, the place follows
                    key = next((c.strip() for c in row.cells if c.strip()), "")
                    chunk_text = "\n".join(x for x in (f"{key} — {doc.get('title', '')}", crumbs, caption, body) if x)
                else:
                    chunk_text = head(caption, body)
                out.append(make_record(
                    doc, f"{table_id}:r{row.index}", "table_row", chunk_text,
                    [(doc_id, row.start, row.end)], unit.page, pure_versions([row.versions], default),
                    parent_id=table_id, entity=row.entity))
        if mode in ("full", "both") and unit.rows:
            windows = table_windows(unit, table_cfg["max_chars"])
            for wi, rows in enumerate(windows):
                header = text[unit.header[0]:unit.header[1]] if unit.header else ""
                body = text[rows[0].start:rows[-1].end]
                sources = ([(doc_id, *unit.header)] if unit.header else []) + [(doc_id, rows[0].start, rows[-1].end)]
                if len(windows) == 1 and unit.header:
                    sources = [(doc_id, unit.start, unit.end)]
                chunk_id = table_id if len(windows) == 1 else f"{table_id}:w{wi}"
                out.append(make_record(
                    doc, chunk_id, "table", head(caption, header, body), sources, unit.page,
                    pure_versions([r.versions for r in rows], default),
                    parent_id=None if len(windows) == 1 else table_id))

    run = []
    for unit in document_units(doc):
        if unit.kind in PROSE_KINDS:
            run.append(unit)
            continue
        caption = None
        last = run[-1] if run else None
        if last and last.kind in ("paragraph", "box") and last.text.rstrip().endswith(":") \
                and len(last.text) <= CAPTION_MAX:
            caption = last.text.strip()
        elif run and all(u.kind == "heading" for u in run):
            caption = " / ".join(u.text.strip() for u in run)
        emit_prose(run)
        run = []
        emit_table(unit, caption)
    emit_prose(run)
    return out
