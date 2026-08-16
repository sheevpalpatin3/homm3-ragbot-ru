"""Acceptance: a reproducible sample of documents for manual review.

    uv run python scripts/metadata_review.py [--n 30] [--seed 42]

Writes data/review/metadata_sample.md: for every sampled document its metadata
(type, versions, entity, aliases, linked entities) and the start of its text,
followed by a "Вердикт" line for the reviewer. The sample keeps the corpus
proportions of the two sources.
"""
import argparse
import random
from collections import Counter
from pathlib import Path

from h3rag.jsonl import read_jsonl

NORMALIZED = Path("data/normalized")
OUT = Path("data/review/metadata_sample.md")


def pages_of(doc):
    pages = sorted({s["page"] for s in doc["spans"] if s.get("page")})
    if not pages:
        return doc.get("url") or "-"
    return f"стр. {pages[0]}" if len(pages) == 1 else f"стр. {pages[0]}–{pages[-1]}"


def describe(doc, i):
    blocks = Counter(b["type"] for b in doc["blocks"])
    linked = sum(1 for b in doc["blocks"] if b.get("rows") for r in b["rows"] if r.get("entity"))
    rows = sum(len(b["rows"]) for b in doc["blocks"] if b.get("rows"))
    text = doc["text"][:700].replace("\n", "\n> ")
    return "\n".join([
        f"## {i}. `{doc['doc_id']}`",
        "",
        f"- **Путь:** {' › '.join(doc['section_path'])}",
        f"- **Где:** {pages_of(doc)} · язык {doc['lang']} · {len(doc['text'])} симв.",
        f"- **entity_type:** `{doc['entity_type']}`",
        f"- **versions:** `{doc['versions']}`",
        f"- **entity_name:** {doc['entity_name'] or '—'}",
        f"- **aliases:** {', '.join(doc['aliases'][:10]) or '—'}",
        f"- **entities (связано строк {linked} из {rows}):** {', '.join(doc['entities'][:12]) or '—'}",
        f"- **блоки:** {dict(blocks)}",
        "",
        "> " + text,
        "",
        "**Вердикт:** ",
        "",
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="overwrite a file that may hold verdicts")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} already exists and may hold review verdicts; pass --force to regenerate it")
        return

    docs = {src: list(read_jsonl(NORMALIZED / f"{src}.jsonl")) for src in ("fizmig", "hota_doc")}
    total = sum(len(v) for v in docs.values())
    rng = random.Random(args.seed)
    sample = []
    for src, items in docs.items():
        k = round(args.n * len(items) / total)
        sample += rng.sample(items, k)
    sample = sample[: args.n]

    out.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# Этап 2: ручная проверка метаданных",
        "",
        f"Выборка: {len(sample)} документов, seed {args.seed}, пропорционально источникам "
        f"({', '.join(f'{k}: {len(v)}' for k, v in docs.items())}).",
        "Критерий ТЗ: метаданные верны не меньше чем в 28 из 30.",
        "Документ верен, если правильны entity_type и versions, а entity_name/aliases",
        "либо верны, либо пусты там, где документ не про одну сущность.",
        "",
    ]
    out.write_text("\n".join(header + [describe(d, i) for i, d in enumerate(sample, 1)]), encoding="utf-8")
    print(f"{len(sample)} documents -> {out}")


if __name__ == "__main__":
    main()
