"""Metadata: entity type, versions, entity name, aliases, linked entities.

Rules come from configs/enrich.yaml. Nothing here guesses with a model: every
value can be traced to a section number, an id path, a version icon in the PDF
or a glossary entry.
"""
import re

from h3rag.enrich.entities import norm


def fizmig_number(doc_id):
    """'fizmig:3.1/Существа_Замка' -> '3.1'; 'fizmig:10.5' -> '10.5'."""
    rest = doc_id.split(":", 1)[1]
    return rest.split("/", 1)[0].split("~", 1)[0]


VERSION_ORDER = ["RoE", "SoD", "HotA"]


def _squash(text):
    return re.sub(r"[\s_]+", "", text).lower()


def title_marks(doc):
    """Version marks on the blocks that spell out the section title.

    An icon inside a title splits it into several blocks ("6." + "[SoD]
    ИСПРАВЛЕННЫЕ БАГИ..."), so the leading blocks are read until they add up to
    the title. Only an icon at the start of the title counts (after an ordinal
    such as "6."): an icon in the middle marks one word ("Дыхание драконов,
    Огненных птиц и [HotA] Механиков"), not the section.
    """
    target = _squash(re.sub(r"^\d+(?:\.\d+)*\s+", "", doc.title))
    seen, marks = "", set()
    for block in doc.blocks[:4]:
        piece = _squash(re.sub(r"^\d+(?:\.\d+)*\s+", "", block.text)) if not seen else _squash(block.text)
        if not piece or not (target.startswith(seen + piece) or (seen + piece).startswith(target)):
            break
        if not seen or re.fullmatch(r"\d+\.?", seen):
            marks.update(block.versions)
        seen += piece
        if len(seen) >= len(target):
            break
    return sorted(marks, key=VERSION_ORDER.index) if seen and target.startswith(seen[: len(target)]) else []


def inherit_title_versions(docs):
    """A subsection without its own icon inherits the icon of the nearest ancestor
    ("8.4 Редактор шаблонов" is a HotA feature, so are all its subsections)."""
    marked = {tuple(d.section_path): title_marks(d) for d in docs if d.source == "fizmig"}
    for d in docs:
        if d.source != "fizmig" or marked.get(tuple(d.section_path)):
            continue
        path = tuple(d.section_path)
        for k in range(len(path) - 1, 0, -1):
            if marked.get(path[:k]):
                d.versions = list(marked[path[:k]])
                break


def longest_prefix(number, table):
    best = None
    for key in table:
        if number == key or number.startswith(key + "."):
            if best is None or len(key) > len(best):
                best = key
    return table[best] if best is not None else None


class Tagger:
    def __init__(self, cfg, registry, hota_entities):
        self.cfg = cfg
        self.registry = registry
        self.hota_entities = hota_entities  # english id path -> entity id
        self.hota_types = [(re.compile(r["path"]), r["type"]) for r in cfg["hota_doc_types"]]

    def hota_type(self, path):
        return next((t for rx, t in self.hota_types if rx.search(path)), None)

    # ---- document level ----

    def _fizmig(self, doc):
        number = fizmig_number(doc.doc_id)
        doc.entity_type = longest_prefix(number, self.cfg["fizmig_section_types"]) or "unknown"
        doc.versions = list(self.cfg["default_versions"])
        title_path = " / ".join(doc.section_path)
        for rule in self.cfg["fizmig_versions"]:
            if "number" in rule and (number == rule["number"] or number.startswith(rule["number"] + ".")):
                doc.versions = list(rule["versions"])
                break
            if "title_regex" in rule and re.search(rule["title_regex"], title_path):
                doc.versions = list(rule["versions"])
                break
        # a version icon on the section's own heading ("[HotA] БАШНЯ" in the
        # building trees) marks the whole section
        marks = title_marks(doc)
        if marks:
            doc.versions = marks
        title_type = longest_prefix(number, self.cfg.get("fizmig_title_types", {}))
        types = [t for t in (title_type, doc.entity_type) if t]
        entity = self.registry.lookup_canonical(doc.title, types)
        if entity is not None:
            self._set_entity(doc, entity)

    def _hota(self, doc):
        path = doc.doc_id.split(":", 2)[2]
        doc.entity_type = self.hota_type(path) or "unknown"
        doc.versions = ["HotA"]
        eid = self.hota_entities.get(path)
        if eid:
            self._set_entity(doc, self.registry.entities[eid])

    def _set_entity(self, doc, entity):
        doc.entity_name = entity.name
        doc.aliases = list(entity.aliases)
        if entity.id not in doc.entities:
            doc.entities.insert(0, entity.id)

    # ---- table rows ----

    def _link_rows(self, doc):
        """row.entity from the key (first) cell; row.refs from the cells that name other entities.

        A key cell with two names ("Книга заклинаний Книга магии") links by its
        leading words, but only to an entity of the document's own type.
        """
        rules = [r for r in self.cfg.get("row_refs", []) if doc.doc_id.startswith(r["doc_prefix"])]
        for block in doc.blocks:
            if block.type != "table" or not block.rows:
                continue
            leaves = [c.split(" / ")[-1].strip() for c in block.columns or []]
            for row in block.rows:
                for rule in rules:
                    for column, types in rule["columns"].items():
                        if column in leaves and leaves.index(column) < len(row.cells):
                            ids = self.registry.segment(row.cells[leaves.index(column)], types)
                            if ids:
                                row.refs[column] = ids
                if not row.cells or not norm(row.cells[0]):
                    continue
                entity = self.registry.lookup(row.cells[0], prefer_type=doc.entity_type)
                if entity is None and doc.entity_type:
                    entity = self.registry.lookup_prefix(row.cells[0], doc.entity_type)
                if entity is None:
                    continue
                row.entity = entity.id
                if entity.id not in doc.entities:
                    doc.entities.append(entity.id)

    def tag(self, doc):
        doc.entities = []
        if doc.source == "fizmig":
            self._fizmig(doc)
        elif doc.source == "hota_doc":
            self._hota(doc)
        self._link_rows(doc)
        return doc
