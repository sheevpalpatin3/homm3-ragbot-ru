"""Reranker variants replayed from one set of scores: depth, fusion with the first stage, routing.

A cross-encoder scores every (question, chunk) pair on its own, so the scores of
the top 50 hold every shallower depth and every way of combining them with the
first-stage ranking. `cache` runs the first stage and the reranker once per
query and saves both; `sweep` replays the variants and scores them like
make eval (the same labels, metrics and bootstrap). Time is not replayed:
make eval measures it (stages_ms in the runs).

    uv run python scripts/rerank_sweep.py cache bge-reranker-v2-m3
    uv run python scripts/rerank_sweep.py sweep bge-reranker-v2-m3 --split dev [--category comparison]

Variants (rows of the table):
    none        the first stage (hybrid RRF) as is
    rerank@d    the reranker's order of the top d, the rest behind
    rrf@d:w     RRF of the reranker's order and the first-stage order of the top d; w = weight of the first stage
    route@d     rerank@d, except that a question naming two or more entities keeps the first stage
    cover@d     rerank@d, but every entity the question names keeps its best chunk in the top 5

Read the dev split when choosing; the test split confirms.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from h3rag.chunk.run import CONFIG_PATH as CHUNKING_CONFIG, chunks_path  # noqa: E402
from h3rag.config import load_config  # noqa: E402
from h3rag.evaluation.compare import compare  # noqa: E402
from h3rag.evaluation.labels import label_questions  # noqa: E402
from h3rag.evaluation.metrics import mean_scores  # noqa: E402
from h3rag.evaluation.report import fmt, markdown, select  # noqa: E402
from h3rag.evaluation.runs import assign_splits, evaluate  # noqa: E402
from h3rag.hashing import text_sha256  # noqa: E402
from h3rag.jsonl import read_jsonl  # noqa: E402
from h3rag.pipeline import MODELS_CONFIG, first_stage, retrieval_config  # noqa: E402
from h3rag.retrieve.hybrid import rrf  # noqa: E402

CACHE_DIR = Path("data/eval/rerank_cache")
DEPTH = 50  # the reranker reads this many: no variant goes deeper
COVER = 5   # cover@d: the top that every named entity keeps a chunk in
METRICS = ["ndcg@5", "recall@1", "recall@5", "complete@5", "mrr@10"]
EVAL = load_config("configs/eval.yaml")


def cache_path(reranker, variant=None):
    return CACHE_DIR / f"{chunks_path(variant).stem}__{reranker}.json"


def build_cache(reranker, variant=None):
    """The first-stage ranking (top 100), the reranker's score of its top 50 and the named entities, per query."""
    from h3rag.retrieve.rerank import Reranker
    questions = load_config(EVAL["golden"])["questions"]
    retrieval = retrieval_config(reranker="none")
    retriever = first_stage(retrieval, variant, max(EVAL["k"]))
    matcher = next((r.matcher for r in getattr(retriever, "retrievers", []) if hasattr(r, "matcher")), None)
    spec = load_config(MODELS_CONFIG)["rerankers"][reranker]
    model = Reranker(**spec)
    entries = {}
    for field in EVAL["queries"].values():
        for q in questions:
            hits = retriever.retrieve(q[field])
            ids = [payload["chunk_id"] for _, payload in hits]
            scores = model.score(q[field], [payload["text"] for _, payload in hits[:DEPTH]])
            entries[q[field]] = {"first": ids, "scores": dict(zip(ids, scores)),
                                 "entities": matcher.find(q[field]) if matcher else []}
    path = cache_path(reranker, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    setup = {"chunks": chunks_path(variant).as_posix(), "retriever": retriever.kind, "retrieval": retrieval,
             "reranker": spec, "golden_sha256": text_sha256(EVAL["golden"])}
    path.write_text(json.dumps({"setup": setup, "entries": entries}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(entries)} queries -> {path}")


def reranked(entry, depth):
    head = entry["first"][:depth]
    return sorted(head, key=lambda c: -entry["scores"][c]) + entry["first"][depth:]  # stable: ties keep the order


def fused(entry, depth, weight):
    head = entry["first"][:depth]
    order = [c for c, _ in rrf([sorted(head, key=lambda c: -entry["scores"][c]), head], 60, [1.0, weight])]
    return order + entry["first"][depth:]


def routed(entry, depth):
    return entry["first"] if len(entry["entities"]) > 1 else reranked(entry, depth)


def covered(entry, depth, entity_of):
    """rerank@depth, then each named entity's best chunk is lifted into the top COVER (in the reranker's order)."""
    ranking = reranked(entry, depth)
    if len(entry["entities"]) < 2:
        return ranking
    must = []
    for entity in entry["entities"]:
        best = next((c for c in ranking if entity_of.get(c) == entity), None)
        if best and best not in must:
            must.append(best)
    others = [c for c in ranking if c not in must]
    top = sorted(must + others[:max(0, COVER - len(must))], key=ranking.index)
    return top + [c for c in ranking if c not in top]


def variants(entity_of):
    out = {"none": lambda e: e["first"]}
    for d in (10, 20, 30, 50):
        out[f"rerank@{d}"] = lambda e, d=d: reranked(e, d)
    for d in (10, 20, 30, 50):
        for w in (0.5, 1.0, 2.0):
            out[f"rrf@{d}:{w}"] = lambda e, d=d, w=w: fused(e, d, w)
    for d in (20, 50):
        out[f"route@{d}"] = lambda e, d=d: routed(e, d)
        out[f"cover@{d}"] = lambda e, d=d: covered(e, d, entity_of)
    return out


def sweep(reranker, split, category, variant=None):
    data = json.loads(cache_path(reranker, variant).read_text(encoding="utf-8"))
    if data["setup"]["golden_sha256"] != text_sha256(EVAL["golden"]):
        print("WARN the golden set changed since the cache was built")
    chunk_cfg = load_config(CHUNKING_CONFIG)
    texts = {d["doc_id"]: d["text"] for p in chunk_cfg["inputs"] for d in read_jsonl(p)}
    chunks = list(read_jsonl(data["setup"]["chunks"]))
    entity_of = {c["chunk_id"]: c.get("entity") for c in chunks}
    questions = load_config(EVAL["golden"])["questions"]
    labels, splits = label_questions(questions, texts, chunks), assign_splits(questions, EVAL["dev_share"])
    depth, ks, mrr_k = max(EVAL["k"]), EVAL["k"], EVAL["mrr_k"]
    runs = {}
    for name, rank in variants(entity_of).items():
        def search(query, rank=rank):
            ranking = rank(data["entries"][query])
            return [(c, 1.0 - i / len(ranking)) for i, c in enumerate(ranking)]
        results = evaluate(questions, labels, search, EVAL["queries"], depth, EVAL["keep"], splits)
        runs[name] = {"results": results, "eval": {"k": ks, "mrr_k": mrr_k}}
    boot = EVAL["bootstrap"]
    print(f"{cache_path(reranker, variant).name}: {data['setup']['retriever']}; "
          f"split {split or 'all'}, category {category or 'all'}")
    for lang in EVAL["queries"]:
        base = {**runs["none"], "results": select(runs["none"]["results"], lang=lang, split=split, category=category)}
        rows = []
        for name, run in runs.items():
            chosen = select(run["results"], lang=lang, split=split, category=category)
            means, counts = mean_scores(chosen, ks, mrr_k)
            row = [name, counts[f"mrr@{mrr_k}"], *[fmt(means.get(m)) for m in METRICS]]
            diff = compare(base, {**run, "results": chosen}, ["ndcg@5"], lang, split, boot["samples"], boot["seed"])
            rows.append(row + (diff[0][5:8] if name != "none" and diff else ["", "", ""]))
        print(f"\n{lang}:\n" + markdown(["variant", "n", *METRICS, "Δ ndcg@5", "95% interval", "better / worse"],
                                        rows))


def main():
    parser = argparse.ArgumentParser(description="Replay reranker variants from cached scores")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache", help="run the first stage and the reranker once per query")
    c.add_argument("reranker")
    c.add_argument("--variant", help="chunking variant (default: active)")
    s = sub.add_parser("sweep", help="score the variants from the cache")
    s.add_argument("reranker")
    s.add_argument("--variant", help="chunking variant (default: active)")
    s.add_argument("--split", choices=["dev", "test"])
    s.add_argument("--category")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.cmd == "cache":
        build_cache(args.reranker, args.variant)
    else:
        sweep(args.reranker, args.split, args.category, args.variant)


if __name__ == "__main__":
    main()
