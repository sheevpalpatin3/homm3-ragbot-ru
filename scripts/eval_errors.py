"""Error analysis across evaluation runs: why facts are missed, and by which strategy.

    uv run python scripts/eval_errors.py types [--k 5] [--lang ru] [--split dev]      # failure types per run
    uv run python scripts/eval_errors.py matrix [--split dev] [--k 5] [--fails]       # question x run, worst fact rank
    uv run python scripts/eval_errors.py cases RUN [--k 5] [--split dev]              # read the failures of one run

Failure types of a fact missed in the top k: "late" (found at k+1..100) or "deep"
(not in the top 100), and what the top k holds instead: a chunk of the relevant
table (another row, the table, a group of rows), another chunk of the relevant
document, or nothing from it ("elsewhere"). Runs default to every named run; the
chunk file of each run is read to know chunk kinds, tables and documents.

Read the failures of the dev split only when the result feeds a design decision:
the test split stays for confirming it (dev / test).
"""
import argparse
import sys
from collections import Counter, defaultdict

from h3rag.config import load_config
from h3rag.evaluation.labels import label_questions
from h3rag.evaluation.report import markdown, select
from h3rag.evaluation.runs import load_run, numbered_runs, resolve
from h3rag.jsonl import read_jsonl

sys.stdout.reconfigure(encoding="utf-8")
CFG = load_config("configs/eval.yaml")
CHUNK_CFG = load_config("configs/chunking.yaml")
TEXTS = {d["doc_id"]: d["text"] for p in CHUNK_CFG["inputs"] for d in read_jsonl(p)}
QUESTIONS = load_config(CFG["golden"])["questions"]
_cache = {}


def chunks_of(run):
    path = run["setup"]["chunking"]["file"]
    if path not in _cache:
        chunks = list(read_jsonl(path))
        _cache[path] = ({c["chunk_id"]: c for c in chunks}, label_questions(QUESTIONS, TEXTS, chunks))
    return _cache[path]


def kind_of(chunk_id):
    if chunk_id.startswith("card:"):
        return "card"
    tail = chunk_id.split("#")[-1]
    if ":r" in tail:
        return "row"
    if ":g" in tail:
        return "rows"
    if tail.startswith("t"):
        return "table"
    if tail.startswith("p"):
        return "prose"
    return "fixed"


def runs_from(refs):
    paths = [resolve(r, CFG["runs_dir"], CFG["last"]) for r in refs] if refs else [p for p, _ in numbered_runs(CFG["runs_dir"])]
    return [(p.stem[4:] if p.stem[:3].isdigit() else p.stem, load_run(p)) for p in paths]


def failure_type(run, result, fact, k):
    """Why a fact is not in the top k: late / deep, and what the top k holds instead."""
    by_id, labels = chunks_of(run)
    relevant = labels[result["qid"]]["facts"][fact]
    rel_docs = {s["doc_id"] for cid in relevant for s in by_id[cid]["sources"]}
    rel_parents = {by_id[cid]["parent_id"] or cid for cid in relevant}
    top = [cid for cid, _ in result["top"][:k]]
    top_parents = {by_id[cid]["parent_id"] or cid for cid in top}
    top_docs = {s["doc_id"] for cid in top for s in by_id[cid]["sources"]}
    rank = result["fact_ranks"][fact]
    depth = "late" if rank is not None else "deep"
    if rel_parents & top_parents:
        place = "same table"
    elif rel_docs & top_docs:
        place = "same doc"
    else:
        place = "elsewhere"
    return depth, place


def cmd_types(args):
    rows = []
    for name, run in runs_from(args.runs):
        results = [r for r in select(run["results"], args.lang, args.split, args.category) if r["fact_ranks"]]
        types, missed, facts = Counter(), 0, 0
        distinct_docs, kinds = [], Counter()
        for r in results:
            by_id, _ = chunks_of(run)
            top = [cid for cid, _ in r["top"][:args.k]]
            distinct_docs.append(len({by_id[c]["doc_id"] for c in top}))
            kinds.update(kind_of(c) for c in top)
            for fact, rank in r["fact_ranks"].items():
                facts += 1
                if rank is None or rank > args.k:
                    missed += 1
                    types[failure_type(run, r, fact, args.k)] += 1
        total_kinds = sum(kinds.values())
        rows.append([name, len(results), f"{missed}/{facts}",
                     types[("late", "same table")], types[("late", "same doc")], types[("late", "elsewhere")],
                     types[("deep", "same table")] + types[("deep", "same doc")], types[("deep", "elsewhere")],
                     f"{sum(distinct_docs) / len(distinct_docs):.2f}",
                     ", ".join(f"{k} {v / total_kinds:.0%}" for k, v in kinds.most_common())])
    print(f"facts missed in top {args.k}; {args.lang} {args.split or 'all'} {args.category or ''}\n")
    print(markdown(["run", "queries", "missed", "late: same table", "late: same doc", "late: elsewhere",
                    "deep: same doc/table", "deep: elsewhere", f"docs in top {args.k}", f"kinds in top {args.k}"], rows))
    print("\nlate = found at rank k+1..100, deep = not in the top 100; same table / same doc / elsewhere = "
          "what the top k holds: a chunk of the relevant table (another row, the table, a window), "
          "another chunk of the relevant document, or nothing from it")


def worst(ranks):
    if not ranks:
        return None
    return max(100 if r is None else r for r in ranks.values())


def cmd_matrix(args):
    runs = runs_from(args.runs)
    by_q = defaultdict(dict)
    meta = {}
    for name, run in runs:
        for r in select(run["results"], args.lang, args.split, args.category):
            if r["fact_ranks"]:
                by_q[r["qid"]][name] = worst(r["fact_ranks"])
                meta[r["qid"]] = (r["category"], r["query"])
    rows = []
    for qid in sorted(by_q):
        vals = [by_q[qid].get(n) for n, _ in runs]
        hit = [v is not None and v <= args.k for v in vals]
        if args.all or (any(hit) and not all(hit)) or (args.fails and not any(hit)):
            cell = lambda v: "-" if v is None else (">100" if v == 100 else str(v))
            rows.append([qid, meta[qid][0], *[cell(v) for v in vals], meta[qid][1][:60]])
    print(f"worst fact rank per query ({args.lang}, {args.split or 'all'}); rows where runs disagree at k={args.k}"
          + (" or all fail" if args.fails else "") + "\n")
    print(markdown(["q", "category", *[n for n, _ in runs], "query"], rows))


def cmd_cases(args):
    name, run = runs_from([args.run])[0]
    by_id, labels = chunks_of(run)
    for r in select(run["results"], args.lang, args.split, args.category):
        if not r["fact_ranks"] or all(x is not None and x <= args.k for x in r["fact_ranks"].values()):
            continue
        print(f"\n{r['qid']} [{r['category']}] {r['query']}")
        for fact, rank in r["fact_ranks"].items():
            rel = sorted(labels[r["qid"]]["facts"][fact])[:4]
            print(f"  fact {fact}: rank {rank}; {failure_type(run, r, fact, args.k) if rank is None or rank > args.k else ''}"
                  f" relevant e.g. {rel}")
        for i, (cid, score) in enumerate(r["top"][:args.k], 1):
            text = by_id[cid]["text"].replace("\n", " ⏎ ")
            print(f"   {i}. {score:.3f} {cid}  {text[:args.width]}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("types", "matrix", "cases"):
        p = sub.add_parser(cmd)
        if cmd == "cases":
            p.add_argument("run")
        else:
            p.add_argument("--runs", nargs="*")
        p.add_argument("--k", type=int, default=5)
        p.add_argument("--lang", default="ru")
        p.add_argument("--split", choices=["dev", "test"])
        p.add_argument("--category")
        p.add_argument("--all", action="store_true")
        p.add_argument("--fails", action="store_true")
        p.add_argument("--width", type=int, default=160)
    args = parser.parse_args()
    {"types": cmd_types, "matrix": cmd_matrix, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    main()
