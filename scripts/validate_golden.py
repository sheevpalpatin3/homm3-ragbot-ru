"""Check the golden set against the normalized corpus.

    uv run python scripts/validate_golden.py [--file eval/golden/questions.yaml]
    uv run python scripts/validate_golden.py --set synthetic     # eval/golden/synthetic.yaml

Errors (exit code 1): broken schema, unknown doc_id, a quote that is not in its
document. Warnings: things that are allowed but usually mean a labeling slip.
Quotes are compared with whitespace collapsed, so line breaks inside a quote do
not matter; everything else (case, punctuation, "ё") must match the document.

Evidence items with the same `fact` are alternatives (any one of them supports
the fact); a question with several facts needs one item per fact. Either every
evidence item of a question has a `fact`, or none has (then it is a single fact).
"""
import argparse
import re
import sys
from collections import Counter

from h3rag.config import load_config
from h3rag.jsonl import read_jsonl

CATEGORIES = {  # category -> share of the set from the spec
    "entity": 0.25,
    "numeric": 0.20,
    "comparison": 0.15,
    "version": 0.15,
    "multi_hop": 0.10,
    "no_answer": 0.15,
}
SETS = {  # --set -> (default file, id pattern, categories with their target shares; None: no target)
    "golden": ("eval/golden/questions.yaml", r"q\d{3}", CATEGORIES),
    "synthetic": ("eval/golden/synthetic.yaml", r"s\d{3}", {"spec_creature": None, "spec_spell": None}),
}
VERSIONS = {None, "SoD", "HotA"}
REQUIRED = ["id", "category", "question", "question_en", "version", "answer", "evidence"]
SOURCES = ["data/normalized/fizmig.jsonl", "data/normalized/hota_doc.jsonl"]


def squash(text):
    return re.sub(r"\s+", " ", text).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=SETS, default="golden", help="golden (default) or synthetic")
    parser.add_argument("--file", help="default: the file of the set")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    default_file, id_pattern, categories = SETS[args.set]

    questions = load_config(args.file or default_file)["questions"]
    docs = {d["doc_id"]: squash(d["text"]) for src in SOURCES for d in read_jsonl(src)}
    entities = {e["id"] for e in read_jsonl("data/normalized/entities.jsonl")}
    errors, warnings = [], []
    total_facts = 0

    seen_ids, seen_text = set(), {}
    for q in questions:
        qid = q.get("id", "?")
        for key in REQUIRED:
            if key not in q:
                errors.append(f"{qid}: missing field '{key}'")
        if qid in seen_ids:
            errors.append(f"{qid}: duplicate id")
        seen_ids.add(qid)
        if not re.fullmatch(id_pattern, str(qid)):
            errors.append(f"{qid}: id must match {id_pattern}")
        text = squash(q.get("question") or "")
        if text in seen_text:
            errors.append(f"{qid}: same question as {seen_text[text]}")
        seen_text[text] = qid
        if not text or not squash(q.get("question_en") or ""):
            errors.append(f"{qid}: empty question or question_en")
        cat = q.get("category")
        if cat not in categories:
            errors.append(f"{qid}: unknown category '{cat}'")
        if q.get("version") not in VERSIONS:
            errors.append(f"{qid}: version must be SoD, HotA or null")

        evidence = q.get("evidence") or []
        other = q.get("other_version_evidence") or []
        if cat == "no_answer" and evidence:
            errors.append(f"{qid}: no_answer must have no evidence")
        if cat != "no_answer" and not evidence:
            errors.append(f"{qid}: needs at least one evidence")
        if cat == "version":
            if q.get("version") is None:
                errors.append(f"{qid}: a version question must say which version it asks about")
            if not other:
                warnings.append(f"{qid}: version question without other_version_evidence")
        facts = [ev.get("fact") for ev in evidence]
        if any(facts) and not all(facts):
            errors.append(f"{qid}: either every evidence item has a fact or none has")
        n_facts = len(set(facts)) if any(facts) else 1
        total_facts += n_facts if evidence else 0
        if cat not in ("entity", "numeric", "version", "no_answer") and n_facts < 2:
            warnings.append(f"{qid}: {cat} usually needs two or more facts")

        for kind, items in (("evidence", evidence), ("other_version_evidence", other)):
            for ev in items:
                doc_id, quote = ev.get("doc_id"), squash(ev.get("quote") or "")
                if doc_id not in docs:
                    errors.append(f"{qid}: {kind}: unknown doc_id {doc_id}")
                    continue
                if not quote:
                    errors.append(f"{qid}: {kind}: empty quote for {doc_id}")
                elif quote not in docs[doc_id]:
                    errors.append(f"{qid}: {kind}: quote not found in {doc_id}: «{quote[:80]}»")
                elif len(quote) > 300:
                    warnings.append(f"{qid}: {kind}: long quote ({len(quote)} chars) may span chunks")
                elif docs[doc_id].count(quote) > 1:
                    warnings.append(f"{qid}: {kind}: quote occurs {docs[doc_id].count(quote)} times in "
                                    f"{doc_id}, every occurrence counts: «{quote[:60]}»")
        for e in q.get("entities") or []:
            if e not in entities:
                warnings.append(f"{qid}: entity {e} is not in the registry")

    counts = Counter(q.get("category") for q in questions)
    total = len(questions)
    print(f"{total} questions")
    print(f"{'category':<13} {'count':>5} {'share':>6} {'target':>6}")
    for cat, target in categories.items():
        n = counts.get(cat, 0)
        print(f"{cat:<13} {n:>5} {n / max(total, 1):>6.0%} {'' if target is None else f'{target:.0%}':>6}")
    by_version = Counter(q.get("version") or "-" for q in questions)
    print("asked version:", dict(by_version))
    print(f"evidence quotes: {sum(len(q.get('evidence') or []) for q in questions)}, facts: {total_facts}")
    for w in warnings:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print(f"{len(errors)} errors, {len(warnings)} warnings")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
