"""What a change must leave as it was, checked by code.

    uv run python scripts/invariants.py ranks 038 last           # two retrieval runs, query by query
    uv run python scripts/invariants.py answers 001 --langs ru   # an answer run against today's code

ranks: every query's fact ranks (the rank of each labelled fact) in run B equal
    those of run A, so every metric does too. The top-10 order is reported
    alongside: Qdrant's HNSW graph and fp16 embeddings may swap unlabelled chunks.
answers: for every answer of the run, today's code builds the request the run
    sent (the system prompt, the sources from the chunk file, the version line,
    the question): its key is in the LLM cache and the cached reply is the run's
    answer (the reply's <answer>, after its quotes). No model is
    called.
"""
import argparse
import json
import sys
from pathlib import Path

from h3rag.chunk.run import chunks_path
from h3rag.config import load_config
from h3rag.evaluation.runs import load_run, resolve
from h3rag.generate.answer import split_reply, user_message
from h3rag.generate.llm import LLM
from h3rag.hashing import text_sha256
from h3rag.jsonl import read_jsonl
from h3rag.pipeline import MODELS_CONFIG, PROMPTS_CONFIG

EVAL_CONFIG = "configs/eval.yaml"


def by_query(run):
    return {(r["qid"], r["lang"]): r for r in run["results"]}


def ranks(args, cfg):
    a = by_query(load_run(resolve(args.a, cfg["runs_dir"], cfg["last"])))
    b = by_query(load_run(resolve(args.b, cfg["runs_dir"], cfg["last"])))
    shared = sorted(set(a) & set(b))
    differ = [k for k in shared if a[k]["fact_ranks"] != b[k]["fact_ranks"]]
    order = sum(1 for k in shared if [c for c, _ in a[k]["top"]] == [c for c, _ in b[k]["top"]])
    print(f"queries in both: {len(shared)} (only in A: {len(set(a) - set(b))}, only in B: {len(set(b) - set(a))})")
    print(f"fact ranks equal: {len(shared) - len(differ)} of {len(shared)}; top-10 order equal: {order}")
    for k in differ[:20]:
        print(f"  {k[0]} {k[1]}: {a[k]['fact_ranks']} -> {b[k]['fact_ranks']}")
    return not differ and len(shared) == len(a) == len(b)


def answers(args, cfg):
    run = load_run(resolve(args.run, cfg["answers_dir"], cfg["answers_last"]))
    chunk_file = Path(run["setup"]["chunking"].get("file") or chunks_path(None))  # the run's chunks
    payloads = {c["chunk_id"]: c for c in read_jsonl(chunk_file)}
    cut = run["eval"].get("version_cut", False)  # the sources the model saw were cut to the version
    gen = load_config(MODELS_CONFIG)["generator"]
    llm = LLM.from_config(gen, cfg["llm_cache"])
    system = load_config(PROMPTS_CONFIG)["system_prompt"]
    langs = set(args.langs.split(","))
    counts = {"same": 0, "not in the cache": 0, "other text": 0, "chunk gone": 0}
    for r in run["results"]:
        if r["lang"] not in langs or r["gen"] is None:  # a gated refusal asked no model
            continue
        if any(c not in payloads for c in r["hits"]):
            counts["chunk gone"] += 1
            continue
        hits = [(0.0, payloads[c]) for c in r["hits"]]
        path = Path(cfg["llm_cache"]) / f"{llm.key(system, user_message(r['query'], hits, r['version'], cut))}.json"
        if not path.is_file():
            counts["not in the cache"] += 1
            continue
        text = json.loads(path.read_text(encoding="utf-8"))["text"]
        replies = (text, split_reply(text)[1])  # the whole reply of a prompt without tags, else its <answer>
        same = r["answer"] in replies or r["answer"].endswith(tuple("\n\n" + t for t in replies))  # a cut answer is marked
        counts["same" if same else "other text"] += 1
    total = sum(counts.values())
    print(f"{run['name']}, {','.join(sorted(langs))}: {total} answers — " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if run["setup"].get("prompts_sha256") != text_sha256(PROMPTS_CONFIG):
        print(f"NOTE {PROMPTS_CONFIG} changed since the run: the requests are built with today's prompt")
    return counts["same"] == total


def main():
    parser = argparse.ArgumentParser(description="Check that a change left retrieval or answers as they were")
    sub = parser.add_subparsers(dest="check", required=True)
    p = sub.add_parser("ranks", help="fact ranks of two retrieval runs")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("answers", help="an answer run against today's request and the LLM cache")
    p.add_argument("run")
    p.add_argument("--langs", default="ru,en")
    args = parser.parse_args()
    cfg = load_config(EVAL_CONFIG)
    ok = ranks(args, cfg) if args.check == "ranks" else answers(args, cfg)
    print("OK" if ok else "DIFFERENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
