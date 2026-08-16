"""Entry point: raw sources -> normalized, enriched documents.

    uv run python -m h3rag.normalize.run

data/interim/     the structural parse of the PDF. It takes ~5 minutes, so it is
                  reused while the PDF, its config section and PARSER_VERSION are
                  unchanged. Bump PARSER_VERSION after changing parsing code.
data/normalized/  fizmig.jsonl, hota_doc.jsonl (documents with metadata),
                  entities.jsonl (the registry), manifest.json (counts, hashes).

Once the golden set quotes evidence from these texts, treat the files as
frozen: manifest.json records their sha256, and the eval can check it.
"""
import json
from collections import Counter
from pathlib import Path

from h3rag.config import load_config
from h3rag.enrich.entities import Registry, add_glossary, add_hota_docs
from h3rag.enrich.tagger import Tagger, inherit_title_versions
from h3rag.hashing import config_hash, file_sha256
from h3rag.jsonl import read_jsonl, write_jsonl
from h3rag.normalize.fizmig_pdf import parse_pdf, settings_from_config
from h3rag.normalize.hota_html import parse_pages
from h3rag.normalize.render import render_document
from h3rag.normalize.schema import Document

PARSER_VERSION = 3
NORMALIZE_CONFIG = "configs/normalize.yaml"
ENRICH_CONFIG = "configs/enrich.yaml"
OUT_DIR = Path("data/normalized")


def fizmig_documents(cfg):
    interim = Path(cfg["interim"])
    glossary_path = interim.with_name(interim.stem + "_glossary.jsonl")
    meta_path = interim.with_suffix(".meta.json")
    key = config_hash({"pdf_sha256": file_sha256(cfg["pdf"]), "config": cfg, "parser": PARSER_VERSION})
    if interim.exists() and meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")).get("key") == key:
        print(f"fizmig: interim cache hit ({interim})")
        docs = [Document.from_dict(d) for d in read_jsonl(interim)]
        return docs, list(read_jsonl(glossary_path))
    print("fizmig: parsing the PDF (a few minutes)...")
    docs, entries = parse_pdf(cfg["pdf"], settings_from_config(cfg), cfg["source_version"],
                              cfg.get("skip_titles", []), glossary_number=cfg.get("glossary_section"))
    write_jsonl(interim, [d.to_dict() for d in docs])
    write_jsonl(glossary_path, entries)
    meta_path.write_text(json.dumps({"key": key, "parser": PARSER_VERSION}, indent=2), encoding="utf-8")
    return docs, entries


def hota_documents(cfg):
    raw = Path(cfg["raw_dir"])
    en, ru = (json.loads((raw / f"{k}.json").read_text(encoding="utf-8")) for k in cfg["pages"])
    return parse_pages(en, ru)


def summary(docs):
    types = Counter(d.entity_type for d in docs)
    unknown = types.get("unknown", 0)
    return {
        "documents": len(docs),
        "chars": sum(len(d.text) for d in docs),
        "unknown_type_share": round(unknown / max(len(docs), 1), 4),
        "entity_types": dict(types.most_common()),
        "versions": dict(Counter("+".join(d.versions) for d in docs).most_common()),
        "with_entity_name": sum(1 for d in docs if d.entity_name),
        "tables": sum(1 for d in docs for b in d.blocks if b.type == "table"),
        "linked_rows": sum(1 for d in docs for b in d.blocks if b.rows for r in b.rows if r.entity),
        "table_rows": sum(len(b.rows) for d in docs for b in d.blocks if b.rows),
    }


def main():
    ncfg = load_config(NORMALIZE_CONFIG)
    ecfg = load_config(ENRICH_CONFIG)

    fizmig, glossary = fizmig_documents(ncfg["fizmig"])
    hota = hota_documents(ncfg["hota_doc"])

    registry = Registry()
    add_glossary(registry, glossary, ecfg["glossary_categories"], ecfg["default_versions"])
    tagger = Tagger(ecfg, registry, {})
    hota_entities = add_hota_docs(registry, hota, tagger.hota_type, ecfg["hota_doc_entity_paths"])
    tagger.hota_entities = hota_entities

    for d in fizmig + hota:
        tagger.tag(d)
        render_document(d)  # table rows do not change text, but keep spans in sync
    inherit_title_versions(fizmig)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "fizmig": (OUT_DIR / "fizmig.jsonl", fizmig),
        "hota_doc": (OUT_DIR / "hota_doc.jsonl", hota),
    }
    manifest = {"parser_version": PARSER_VERSION, "sources": {}}
    for source, (path, docs) in outputs.items():
        write_jsonl(path, [d.to_dict() for d in docs])
        manifest["sources"][source] = {"path": path.as_posix(), "sha256": file_sha256(path), **summary(docs)}
    ent_path = OUT_DIR / "entities.jsonl"
    write_jsonl(ent_path, registry.records())
    manifest["entities"] = {
        "path": ent_path.as_posix(),
        "count": len(registry.entities),
        "by_type": dict(Counter(e.type for e in registry.entities.values()).most_common()),
        "hota_only": sum(1 for e in registry.entities.values() if e.versions == ["HotA"]),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
