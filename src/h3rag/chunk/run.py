"""Chunk the normalized corpus with one variant of configs/chunking.yaml.

    uv run python -m h3rag.chunk.run                       # the `active` variant
    uv run python -m h3rag.chunk.run --variant struct_rows
    uv run python -m h3rag.chunk.run --all                 # every variant

Output: data/chunks/<hash>.jsonl and <hash>.meta.json, where the hash covers the
variant config, the input files and CHUNKER_VERSION. A file that already exists
is not rebuilt, so CHUNKER_VERSION has to go up whenever the code starts writing
different chunks for the same config (the hash cannot see code changes).
"""
import argparse
import collections
import json
from pathlib import Path

from h3rag.chunk import fixed, structured
from h3rag.chunk.cards import build_cards
from h3rag.chunk.units import document_units
from h3rag.config import load_config
from h3rag.hashing import config_hash, file_sha256
from h3rag.jsonl import read_jsonl, write_jsonl

CONFIG_PATH = "configs/chunking.yaml"
CHUNKER_VERSION = 2  # 2: sources / content_kind in every chunk, structured strategy, cards


def variant_inputs(cfg, name):
    variant = cfg["variants"][name]
    inputs = list(cfg["inputs"])
    if variant["strategy"] == "structured" and variant.get("cards"):
        inputs.append(cfg["entities"])
    return inputs


def variant_hash(cfg, name):
    hashes = [file_sha256(p) for p in variant_inputs(cfg, name)]
    return config_hash({"chunker": CHUNKER_VERSION, "chunking": cfg["variants"][name], "inputs_sha256": hashes})


def chunks_path(name=None, cfg=None):
    """Where the chunks of a variant are (or will be) written; None means the active one."""
    cfg = cfg or load_config(CONFIG_PATH)
    name = name or cfg["active"]
    if name not in cfg["variants"]:
        raise SystemExit(f"unknown chunking variant {name!r}; known: {', '.join(cfg['variants'])}")
    return Path(cfg["out"]) / f"{variant_hash(cfg, name)}.jsonl"


def make_chunks(cfg, name):
    variant = cfg["variants"][name]
    docs = [d for path in cfg["inputs"] for d in read_jsonl(path)]
    if variant["strategy"] == "fixed_chars":
        if variant["overlap"] >= variant["size"]:
            raise ValueError(f"overlap={variant['overlap']} >= size={variant['size']}")
        return [c for d in docs for c in fixed.chunk_document(d, variant["size"], variant["overlap"])]
    if variant["strategy"] != "structured":
        raise ValueError(f"unknown strategy {variant['strategy']!r}")
    chunks = [c for d in docs for c in structured.chunk_document(d, variant)]
    if variant.get("cards"):
        units = {d["doc_id"]: document_units(d) for d in docs if d["source"] == "fizmig"}
        entities = list(read_jsonl(cfg["entities"]))
        # a card quotes its main row the way the variant writes rows
        card_cfg = {**variant.get("card", {}), "group_labels": variant["tables"].get("group_labels", False)}
        chunks += build_cards(docs, units, entities, card_cfg)
    return chunks


def build(name, cfg=None, force=False):
    cfg = cfg or load_config(CONFIG_PATH)
    path = chunks_path(name, cfg)
    if path.is_file() and not force:
        print(f"{name}: cache hit {path}")
        return path
    chunks = make_chunks(cfg, name)
    ids = [c["chunk_id"] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: duplicate chunk ids")
    write_jsonl(path, records=chunks)
    kinds = collections.Counter(c["content_kind"] for c in chunks)
    meta = {
        "variant": name,
        "config": cfg["variants"][name],
        "chunker_version": CHUNKER_VERSION,
        "inputs": variant_inputs(cfg, name),
        "inputs_sha256": [file_sha256(p) for p in variant_inputs(cfg, name)],
        "chunks": len(chunks),
        "by_kind": dict(kinds),
    }
    path.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{name}: {len(chunks)} chunks {dict(kinds)} -> {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Chunk the normalized corpus")
    parser.add_argument("--variant", help="a variant from configs/chunking.yaml (default: active)")
    parser.add_argument("--all", action="store_true", help="build every variant")
    parser.add_argument("--force", action="store_true", help="rebuild even if the file exists")
    args = parser.parse_args()
    cfg = load_config(CONFIG_PATH)
    names = list(cfg["variants"]) if args.all else [args.variant or cfg["active"]]
    for name in names:
        build(name, cfg, force=args.force)


if __name__ == "__main__":
    main()
