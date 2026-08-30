"""Entry point: evaluate retrieval on the golden set (make eval).

    uv run python -m h3rag.evaluation.run                                # the active chunking variant
    uv run python -m h3rag.evaluation.run --variant fixed_1000 --name baseline
    uv run python -m h3rag.evaluation.run --only q001,numeric --langs ru  # a subset, for debugging
    uv run python -m h3rag.evaluation.run --set synthetic                # the synthetic multi-hop set

Searches every golden question in every query language of configs/eval.yaml,
prints Recall / MRR / nDCG by category and writes the run to `last` and, with
--name, to eval/runs/NNN_<name>.json. Before searching it checks that every
quote is in the corpus, every fact has a chunk and the collection holds the
chunk file. This module is the glue to this project (chunking variants, the
retriever); the rest of h3rag.evaluation does not know what it evaluates.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the models are on disk (the embedder since make index)

from h3rag.chunk.run import CONFIG_PATH as CHUNKING_CONFIG, chunks_path  # noqa: E402
from h3rag.config import load_config, qdrant_url  # noqa: E402
from h3rag.evaluation.golden import SETS, load_questions, query_variants, question_set, variants_record  # noqa: E402
from h3rag.evaluation.labels import label_questions, texts_fingerprint  # noqa: E402
from h3rag.evaluation.metrics import latency, summarize  # noqa: E402
from h3rag.evaluation.report import (METRICS, category_table, latency_line,  # noqa: E402
                                     other_version_line, unscored_line)
from h3rag.evaluation.runs import (RUN_FORMAT, assign_splits, evaluate, git_state, named_path,  # noqa: E402
                                   save_run)
from h3rag.hashing import file_sha256, text_sha256  # noqa: E402
from h3rag.index.qdrant_store import Qdrant  # noqa: E402
from h3rag.jsonl import read_jsonl  # noqa: E402
from h3rag.pipeline import MODELS_CONFIG, make_retriever, retrieval_config  # noqa: E402

EVAL_CONFIG = "configs/eval.yaml"
INDEX_CONFIG = "configs/index.yaml"
VERSION_SOURCES = ("query", "golden", "none")


def pick(questions, only):
    """The questions whose id or category is in the comma-separated `only`."""
    wanted = set(only.split(","))
    unknown = wanted - {q["id"] for q in questions} - {q["category"] for q in questions}
    if unknown:
        raise SystemExit(f"--only: unknown ids or categories: {', '.join(sorted(unknown))}")
    return [q for q in questions if q["id"] in wanted or q["category"] in wanted]


def device_of(retriever):
    """Where the embedder runs; BM25 alone runs on the CPU."""
    import torch
    while hasattr(retriever, "retriever"):  # a reranker over a retriever
        retriever = retriever.retriever
    parts = getattr(retriever, "retrievers", [retriever])
    embedder = next((r.embedder for r in parts if hasattr(r, "embedder")), None)
    if embedder is None:
        return "cpu"
    device = str(embedder.model.device)
    return f"{device} ({torch.cuda.get_device_name()})" if device.startswith("cuda") else device


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the golden set")
    parser.add_argument("--variant", help="chunking variant (default: active in configs/chunking.yaml)")
    parser.add_argument("--name", help="also save the run as eval/runs/NNN_<name>.json")
    parser.add_argument("--force", action="store_true", help="overwrite the named run of the same name")
    parser.add_argument("--set", choices=SETS, default="golden", help="question set (default: golden)")
    parser.add_argument("--only", help="comma-separated question ids and categories (a debugging subset)")
    parser.add_argument("--langs", help="comma-separated query languages (default: all in configs/eval.yaml)")
    parser.add_argument("--mode", help="dense | sparse | hybrid (default: configs/retrieval.yaml)")
    parser.add_argument("--analyzer", help="BM25 analyzer: snowball | morph | spacy (default: configs/retrieval.yaml)")
    parser.add_argument("--entities", action="store_true", default=None,
                        help="hybrid: add a list per entity the question names (default: configs/retrieval.yaml)")
    parser.add_argument("--reranker", help="none | a reranker of configs/models.yaml (default: configs/retrieval.yaml)")
    parser.add_argument("--rerank-depth", type=int, help="how many candidates the reranker reads")
    parser.add_argument("--rerank-weight", type=float, help="the retriever's vote next to the reranker's (0: none)")
    parser.add_argument("--versions", choices=VERSION_SOURCES, default="query",
                        help="query: the version the question names (default); golden: its `version` field, as an "
                             "API parameter would give it; none: no version filter or boost")
    parser.add_argument("--version-boost", type=float, help="boost of chunks specific to the asked version")
    parser.add_argument("--no-version-filter", action="store_true", help="keep the other version's chunks")
    parser.add_argument("--query-off", help="parts of the query side to switch off: slang,fuzzy,ellipsis,tiers,rewrite")
    parser.add_argument("--rewrite", choices=["added", "all"], help="names the rewrite adds (default: configs)")
    parser.add_argument("--dedup", type=float, help="the dedup threshold (0: off; default: configs/retrieval.yaml)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = question_set(load_config(EVAL_CONFIG), args.set)
    chunk_cfg = load_config(CHUNKING_CONFIG)
    variant = args.variant or chunk_cfg["active"]
    if args.name and args.only:
        raise SystemExit("a subset (--only) is not saved under a name: its numbers do not compare with full runs")
    target = named_path(cfg["runs_dir"], args.name, args.force) if args.name else None
    path = chunks_path(variant, chunk_cfg)
    if not path.is_file():
        raise SystemExit(f"{path} not found: run make chunk V={variant}")
    queries = cfg["queries"]
    if args.langs:
        unknown = set(args.langs.split(",")) - set(queries)
        if unknown:
            raise SystemExit(f"--langs: unknown {', '.join(sorted(unknown))}; known: {', '.join(queries)}")
        queries = {lang: field for lang, field in queries.items() if lang in args.langs.split(",")}
    questions = load_questions(cfg)  # with the player and typo variants
    queries = {lang: field for lang, field in queries.items() if any(field in q for q in questions)}
    splits = assign_splits(questions, cfg["dev_share"])  # over the whole set: a subset keeps the same splits
    if args.only:
        questions = pick(questions, args.only)

    texts = {d["doc_id"]: d["text"] for p in chunk_cfg["inputs"] for d in read_jsonl(p)}
    chunks = list(read_jsonl(path))
    try:
        labels = label_questions(questions, texts, chunks)
    except ValueError as e:
        raise SystemExit(f"{e}\ncheck the golden set: uv run python scripts/validate_golden.py") from None

    depth = max(cfg["k"])
    versions = {"detect": False, "filter": False, "boost": 0.0} if args.versions == "none" else {}
    if args.version_boost is not None:
        versions["boost"] = args.version_boost
    if args.no_version_filter:
        versions["filter"] = False
    query_off = args.query_off.split(",") if args.query_off else None
    query = {"rewrite": args.rewrite} if args.rewrite else None
    retrieval = retrieval_config(args.mode, args.analyzer, args.entities, args.reranker, args.rerank_depth,
                                 args.rerank_weight, versions, query_off, query, args.dedup)
    retriever = make_retriever(variant, top_k=depth, mode=retrieval["mode"], analyzer=retrieval["analyzer"],
                               entities=retrieval.get("entity_lists"), reranker=retrieval["reranker"],
                               rerank_depth=retrieval.get("rerank_depth"),
                               rerank_weight=retrieval.get("rerank_weight"), versions=retrieval["versions"],
                               query_off=query_off, query=query, dedup=args.dedup)
    asked = {text: q.get("version") for q in questions for field in queries.values() if field in q
             for _, text in query_variants(q, field)}  # every formulation of a question asks its version
    versioned = retriever
    while not hasattr(versioned, "last_version"):  # the version wrapper sits under the reranker
        versioned = versioned.retriever
    store = Qdrant(url=qdrant_url(load_config(INDEX_CONFIG)))
    for collection in retriever.collections:
        if not store.holds(collection, chunks):  # payload by payload: the same count may hold other texts
            raise SystemExit(f"{collection} does not hold the {len(chunks)} chunks of {path}: "
                             f"rebuild the index of V={variant} (make index, make index-sparse)")

    def search(query):
        version = asked.get(query) if args.versions == "golden" else None  # None: detected from the text
        return [(payload["chunk_id"], score) for score, payload in retriever.retrieve(query, version=version)]

    print(f"{variant}, {retriever.kind}: {len(chunks)} chunks in {', '.join(retriever.collections)}; "
          f"{len(questions)} questions x {', '.join(queries)}")
    started = time.perf_counter()
    results = evaluate(questions, labels, search, queries, depth, cfg["keep"], splits,
                       steps=lambda: getattr(retriever, "last_ms", None),
                       notes=lambda: {"version": versioned.last_version} if versioned.last_version else None)
    elapsed = time.perf_counter() - started

    models = load_config(MODELS_CONFIG)
    meta_path = path.with_suffix(".meta.json")
    chunk_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    run = {
        "format": RUN_FORMAT,
        "name": args.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(elapsed, 1),
        "git": git_state(),
        "setup": {
            "chunking": {"variant": variant, "file": path.as_posix(), "chunks": len(chunks),
                         "chunker_version": chunk_meta.get("chunker_version"),
                         "config": chunk_cfg["variants"][variant]},
            "retriever": {"kind": retriever.kind, "collections": retriever.collections, "depth": depth,
                          "config": retrieval, "embedder": models["embedder"],
                          "reranker": (models.get("rerankers") or {}).get(retrieval["reranker"])},
            "device": device_of(retriever),
            "corpus": {p: file_sha256(p) for p in chunk_cfg["inputs"]},
            # the texts the golden quotes are found in: other texts, other labels
            "texts_sha256": texts_fingerprint(texts),
            "golden": {"file": cfg["golden"], "sha256": text_sha256(cfg["golden"])},
            "variants": variants_record(cfg),
        },
        "eval": {"set": args.set, "k": cfg["k"], "mrr_k": cfg["mrr_k"], "keep": cfg["keep"], "queries": queries,
                 "versions": args.versions,
                 "dev_share": cfg["dev_share"], "questions": len(questions), "only": args.only},
        "summary": {lang: {"groups": summarize([r for r in results if r["lang"] == lang], cfg["k"], cfg["mrr_k"]),
                           "latency_ms": latency([r for r in results if r["lang"] == lang])}
                    for lang in queries},
        "results": results,
    }
    save_run(run, cfg["last"])
    if target:
        save_run(run, target)

    for lang in queries:
        print(f"\n{lang}:\n" + category_table(run, METRICS, lang=lang))
        for line in (other_version_line(run, lang), unscored_line(run, lang), latency_line(run, lang)):
            if line:
                print(line)
    print(f"\n{len(results)} queries in {elapsed:.0f} s; saved to {', '.join(str(p) for p in (cfg['last'], target) if p)}")
    if target and run["git"] and run["git"]["dirty"]:
        print("WARN the code has uncommitted changes: the commit in the run does not fully describe it")


if __name__ == "__main__":
    main()
