"""Find a passage in the normalized corpus to quote in the golden set.

    uv run python scripts/find_in_corpus.py Архангел 250
    uv run python scripts/find_in_corpus.py "Naga Bank" --src hota_doc --ctx 300
    uv run python scripts/find_in_corpus.py Феникс --doc fizmig:3.1

All terms must occur within --ctx characters of the first one (case-insensitive,
"ё" = "е"). The snippet is printed with whitespace collapsed, exactly as
validate_golden.py compares quotes, so a piece of it can be pasted as `quote`.
"""
import argparse
import re
import sys

from h3rag.jsonl import read_jsonl

SOURCES = {"fizmig": "data/normalized/fizmig.jsonl", "hota_doc": "data/normalized/hota_doc.jsonl"}


def fold(text):
    return text.lower().replace("ё", "е")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("terms", nargs="+")
    parser.add_argument("--src", choices=list(SOURCES))
    parser.add_argument("--doc", help="only documents whose doc_id starts with this")
    parser.add_argument("--ctx", type=int, default=200, help="characters around the first term")
    parser.add_argument("--max", type=int, default=10, help="stop after this many hits")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    first, rest = fold(args.terms[0]), [fold(t) for t in args.terms[1:]]
    hits = 0
    for src, path in SOURCES.items():
        if args.src and args.src != src:
            continue
        for doc in read_jsonl(path):
            if args.doc and not doc["doc_id"].startswith(args.doc):
                continue
            text = re.sub(r"\s+", " ", doc["text"])
            low = fold(text)
            start = low.find(first)
            while start >= 0:
                lo, hi = max(0, start - args.ctx), start + len(first) + args.ctx
                if all(t in low[lo:hi] for t in rest):
                    print(f"--- {doc['doc_id']}  ({', '.join(doc['versions'])})")
                    print("   ", text[lo:hi])
                    hits += 1
                    if hits >= args.max:
                        return
                    start = low.find(first, hi)
                else:
                    start = low.find(first, start + 1)
    print(f"[{hits} hits]")


if __name__ == "__main__":
    main()
