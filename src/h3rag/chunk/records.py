"""The chunk record every strategy writes: what Qdrant stores as the payload.

`sources` lists the ranges of normalized document text a chunk was made from.
A chunk's own `text` may be rewritten (a table row as "Здоровье: 250", a
breadcrumb line on top, an entity card built from several documents), so
anything that needs to know where a chunk came from — the golden-set mapping
first of all — uses `sources`, never a search in `text`.
"""

# Document metadata copied into every chunk (and from there into the Qdrant payload).
DOC_FIELDS = ["source", "source_version", "lang", "title", "section_path", "url",
              "entity_type", "entity_name", "aliases"]

SOURCE_LABELS = {"fizmig": "FizMiG", "hota_doc": "HotA"}


def make_record(doc, chunk_id, kind, text, sources, page, versions, parent_id=None, entity=None):
    """sources: [(doc_id, start, end), ...] in the normalized text of those documents."""
    return {
        "chunk_id": chunk_id,
        "doc_id": doc["doc_id"],
        "content_kind": kind,  # prose | table | table_row | table_rows | card | card_links | card_rule | fixed
        "parent_id": parent_id,
        **{k: doc[k] for k in DOC_FIELDS if k in doc},
        "source_version": doc["source_version"],
        "entity": entity,
        "sources": [{"doc_id": d, "start": s, "end": e} for d, s, e in sources],
        "page": page,
        "versions": list(versions),
        "text": text,
    }


def pure_versions(marks, default):
    """One version for the chunk if every part of it carries the same single mark.

    Unmarked parts, or parts marked differently, mean the chunk describes what
    the whole document describes, so it gets the document's versions.
    """
    marks = [tuple(m) for m in marks]
    if marks and all(len(m) == 1 for m in marks) and len(set(marks)) == 1:
        return list(marks[0])
    return list(default)


def breadcrumbs(doc):
    """"FizMiG › III АРМИЯ › 3.1 Существа › Существа Замка": where the chunk sits.

    A document of one version gets it at the end ("… › БАШНЯ [SoD]"): FizMiG has
    SoD and HotA twins of some sections with the same title.
    """
    label = SOURCE_LABELS.get(doc.get("source"), doc.get("source", ""))
    crumbs = " › ".join([label] + list(doc.get("section_path") or [doc.get("title", "")]))
    versions = doc.get("versions") or []
    if len(versions) == 1 and versions[0] != label:
        crumbs += f" [{versions[0]}]"
    return crumbs
