"""Compare chunking variants before any retrieval: sizes, versions, golden-set coverage.

    uv run python scripts/chunk_report.py                       # every variant
    uv run python scripts/chunk_report.py --variants fixed_1000 struct_rows --out docs/x.md

Sizes are in tokens of the embedding model's tokenizer. Versions: how many
FizMiG chunks carry a single version (SoD or HotA) rather than both — what a
version filter can act on. Golden coverage: facts with a relevant chunk (must be
all of them), evidence quotes cut by a chunk boundary (no chunk holds a whole
occurrence), relevant chunks per fact. Missing chunk files are built.
"""
import argparse
import os
import sys
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from h3rag.chunk.run import CONFIG_PATH, build  # noqa: E402
from h3rag.config import load_config  # noqa: E402
from h3rag.evaluation.labels import SourceIndex, facts, quote_spans  # noqa: E402
from h3rag.evaluation.metrics import percentile  # noqa: E402
from h3rag.jsonl import read_jsonl  # noqa: E402

GOLDEN = "eval/golden/questions.yaml"
RERANK_LIMIT = 512  # tokens a typical cross-encoder sees without truncation


def token_counts(texts, tokenizer, batch=512):
    out = []
    for i in range(0, len(texts), batch):
        out += [len(ids) for ids in tokenizer(texts[i:i + batch], add_special_tokens=False)["input_ids"]]
    return out


def report(name, chunks, questions, texts, tokenizer):
    kinds = Counter(c["content_kind"] for c in chunks)
    tokens = token_counts([c["text"] for c in chunks], tokenizer)
    fizmig = [c for c in chunks if c["sources"][0]["doc_id"].startswith("fizmig:")]
    sod = sum(c["versions"] == ["SoD"] for c in fizmig)
    hota = sum(c["versions"] == ["HotA"] for c in fizmig)
    index = SourceIndex(chunks)
    n_facts = with_chunk = relevant = quotes = cut = 0
    for q in questions:
        for spans in facts(q, texts).values():
            n_facts += 1
            ids = set().union(*(index.overlapping(*s) for s in spans))
            with_chunk += bool(ids)
            relevant += len(ids)
        for ev in q.get("evidence") or []:
            quotes += 1
            spans = quote_spans(texts[ev["doc_id"]], ev["quote"])
            cut += not any(index.containing(ev["doc_id"], *s) for s in spans)
    return {
        "variant": name,
        "chunks": len(chunks),
        "kinds": ", ".join(f"{k} {v}" for k, v in kinds.most_common()),
        "tokens p50/p90/max": f"{percentile(tokens, 50)} / {percentile(tokens, 90)} / {max(tokens)}",
        f"> {RERANK_LIMIT} tok": f"{sum(t > RERANK_LIMIT for t in tokens) / len(tokens):.1%}",
        "FizMiG SoD / HotA only": f"{sod / len(fizmig):.0%} / {hota / len(fizmig):.0%}",
        "facts with a chunk": f"{with_chunk}/{n_facts}",
        "quotes cut": f"{cut}/{quotes}",
        "chunks per fact": f"{relevant / n_facts:.1f}",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="*", help="default: every variant in configs/chunking.yaml")
    parser.add_argument("--out", help="also write the table to this markdown file")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from transformers import AutoTokenizer
    cfg = load_config(CONFIG_PATH)
    embedder = load_config("configs/models.yaml")["embedder"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(embedder)
    questions = load_config(GOLDEN)["questions"]
    texts = {d["doc_id"]: d["text"] for path in cfg["inputs"] for d in read_jsonl(path)}

    rows = []
    for name in args.variants or list(cfg["variants"]):
        path = build(name, cfg)
        rows.append(report(name, list(read_jsonl(path)), questions, texts, tokenizer))
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    table = "\n".join(lines)
    print(table)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
