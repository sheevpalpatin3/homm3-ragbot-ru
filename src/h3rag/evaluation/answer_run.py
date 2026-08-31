"""Entry point: answer the golden questions and score the answers (make eval-answers).

    uv run python -m h3rag.evaluation.answer_run                        # dev split, Russian, with the judge
    uv run python -m h3rag.evaluation.answer_run --split all --langs ru,en --name answers_v1
    uv run python -m h3rag.evaluation.answer_run --only q097,q098 --no-judge
    uv run python -m h3rag.evaluation.answer_run --set synthetic --split all
    uv run python -m h3rag.evaluation.answer_run --agent always --langs ru,en

Retrieval goes first, query by query (it holds the GPU). The answers then go
out one at a time by default (--workers 1: a parallel burst made the proxy take
~37 s per answer instead of ~5, and the latency is a measured number); a
refusal's second chance (one more search, one more call; off unless
configured or --second-chance on) and the agent's searches and turns (off
unless configured or --agent) run within their answer. The judge reads the
sources of the final answer; its calls go two
at a time (--judge-workers). Every call passes the disk cache
(configs/eval.yaml: llm_cache), so a re-run pays only for new prompts. The run
is saved to `answers_last` and, with --name, to eval/answers/NNN_<name>.json:
the answers, the code checks, the judge's verdicts and the token usage, but no
text of the sources (they are named by chunk id).
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the local models are on disk; the LLM is a remote API

from h3rag.chunk.run import CONFIG_PATH as CHUNKING_CONFIG, chunks_path  # noqa: E402
from h3rag.config import load_config  # noqa: E402
from h3rag.evaluation.answer_report import print_summary  # noqa: E402
from h3rag.evaluation.answers import expected, summarize_answers  # noqa: E402
from h3rag.evaluation.golden import SETS, load_questions, query_variants, question_set  # noqa: E402
from h3rag.evaluation.judge import Judge  # noqa: E402
from h3rag.evaluation.labels import label_questions  # noqa: E402
from h3rag.evaluation.run import pick  # noqa: E402
from h3rag.evaluation.runs import assign_splits, git_state, named_path, save_run  # noqa: E402
from h3rag.generate.llm import LLM  # noqa: E402
from h3rag.hashing import text_sha256  # noqa: E402
from h3rag.jsonl import read_jsonl  # noqa: E402
from h3rag.generate.assistant import ROUTES  # noqa: E402
from h3rag.pipeline import AGENT_CONFIG, MODELS_CONFIG, PROMPTS_CONFIG, make_assistant, retrieval_config  # noqa: E402

EVAL_CONFIG = "configs/eval.yaml"
VERSION_SOURCES = ("query", "golden", "none")


def version_for(question, source):
    """query: detected from the text (None); golden: the question's field, as an API parameter; none: no version."""
    if source == "none":
        return "any"
    return question.get("version") if source == "golden" else None


def record(q, lang, query, ctx, ans, verdict, split, relevant, qid=None, k=None):
    """One query's record. hits: the sources of the answer, the second chance's when it ran (the first k
    otherwise; k: the gate's refusal read none)."""
    ids = [payload["chunk_id"] for _, payload in ans.get("hits") or ctx["hits"][:k]]
    return {
        "qid": qid or q["id"], "lang": lang, "category": q["category"], "split": split, "query": query,
        "asked_version": q.get("version"), "version": ctx["version"], "hits": ids,
        "best_rerank": round(ctx["best_rerank"], 4) if ctx["best_rerank"] is not None else None,
        "retrieve_ms": ctx["retrieve_ms"], "gated": ans["gated"], "answer": ans["answer"],
        "refusal": ans["refusal"], "citations": ans["citations"], "invalid_citations": ans["invalid_citations"],
        "checkable": ans["checkable"], "quotes": ans.get("quotes", []),
        "expect_found": expected(q, lang, ans),
        "cited_relevant": any(ids[n - 1] in relevant for n in ans["citations"]) if relevant is not None else None,
        "context_relevant": any(c in relevant for c in ids) if relevant is not None else None,
        "gen": None if ans["gated"] else {"usage": ans["usage"], "ms": ans["ms"], "cached": ans["cached"],
                                          "stop_reason": ans["stop_reason"], "model": ans["model"]},
        "second": ans.get("second"),
        "agent": ans.get("agent"),
        "judge": verdict,
    }


def main():
    parser = argparse.ArgumentParser(description="Answer the golden questions and score the answers")
    parser.add_argument("--set", choices=SETS, default="golden", help="question set (default: golden)")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev", help="default: dev")
    parser.add_argument("--langs", default="ru", help="comma-separated query languages (default: ru)")
    parser.add_argument("--only", help="comma-separated question ids and categories")
    parser.add_argument("--name", help="also save the run as eval/answers/NNN_<name>.json")
    parser.add_argument("--force", action="store_true", help="overwrite the named run of the same name")
    parser.add_argument("--no-judge", action="store_true", help="code checks only, no judge calls")
    parser.add_argument("--no-gate", action="store_true",
                        help="the model answers every question (answer_report --gate replays a gate afterwards)")
    parser.add_argument("--workers", type=int, default=1, help="parallel answer calls (default 1)")
    parser.add_argument("--judge-workers", type=int, default=2, help="parallel judge calls (default 2)")
    parser.add_argument("--versions", choices=VERSION_SOURCES, default="query",
                        help="query: the version the question names (default); golden: its `version` field; "
                             "none: no version")
    parser.add_argument("--no-version-cut", action="store_true",
                        help="the sources whole, with the other version's text (configs/retrieval.yaml versions.cut)")
    parser.add_argument("--second-chance", choices=["on", "off"],
                        help="after a refusal, one more call over more sources (default: configs/models.yaml "
                             "generator.second_chance, off by default)")
    parser.add_argument("--agent", choices=["off", *ROUTES],
                        help="the questions the agent answers, searching by itself (default: configs/agent.yaml route)")
    parser.add_argument("--guard", choices=["on", "off"],
                        help="the agent's answer only when it cites a first source (default: configs/agent.yaml)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = question_set(load_config(EVAL_CONFIG), args.set)
    chunk_cfg = load_config(CHUNKING_CONFIG)
    models, prompts = load_config(MODELS_CONFIG), load_config(PROMPTS_CONFIG)
    if args.name and args.only:
        print("NOTE a named subset run: its numbers describe these questions only (eval.only)")
    target = named_path(cfg["answers_dir"], args.name, args.force) if args.name else None
    langs = args.langs.split(",")
    unknown = set(langs) - set(cfg["queries"])
    if unknown:
        raise SystemExit(f"--langs: unknown {', '.join(sorted(unknown))}; known: {', '.join(cfg['queries'])}")
    questions = load_questions(cfg)  # with the player and typo variants
    splits = assign_splits(questions, cfg["dev_share"])
    chosen = [q for q in questions if args.split == "all" or splits[q["id"]] == args.split]
    if args.only:
        chosen = pick(chosen, args.only)

    variant = chunk_cfg["active"]
    path = chunks_path(variant, chunk_cfg)
    texts = {d["doc_id"]: d["text"] for p in chunk_cfg["inputs"] for d in read_jsonl(p)}
    labels = label_questions(chosen, texts, list(read_jsonl(path)))
    second = {"on": True, "off": False}.get(args.second_chance)
    # the cut is set where the assistant is built: the generator and the agent both read it there
    assistant = make_assistant(cache_dir=cfg["llm_cache"], second_chance=second, agent=args.agent,
                               guard={"on": True, "off": False}.get(args.guard),
                               versions={"cut": False} if args.no_version_cut else None)
    if args.no_gate:
        assistant.refuse_below = None
    judge = None
    if not args.no_judge:
        j = models["judge"]
        judge = Judge(LLM.from_config(j, cfg["llm_cache"]), prompts["judge_prompt"])

    started = time.perf_counter()
    jobs = []
    for lang in langs:
        field = cfg["queries"][lang]
        for q in chosen:
            if field in q:
                for qid, text in query_variants(q, field):
                    jobs.append((q, lang, text, assistant.retrieve(text, version_for(q, args.versions)), qid))
    print(f"{variant}, {assistant.retriever.kind}: {len(jobs)} queries retrieved in {time.perf_counter() - started:.0f} s")

    with ThreadPoolExecutor(args.workers) as pool:
        answers = list(pool.map(lambda job: assistant.respond(job[2], job[3]), jobs))

    def grade(job, ans):
        q, _, query, ctx, _ = job
        if judge is None or ans["refusal"]:
            return None
        return judge.grade(query, assistant.generator.context(ans["hits"], ctx["version"]), ans["answer"],
                           q["answer"], ctx["version"], q.get("other_version_answer"))
    with ThreadPoolExecutor(args.judge_workers) as pool:
        verdicts = list(pool.map(lambda pair: grade(*pair), zip(jobs, answers)))
    elapsed = time.perf_counter() - started

    records = []
    for (q, lang, query, ctx, qid), ans, verdict in zip(jobs, answers, verdicts):
        facts = labels[q["id"]]["facts"]
        relevant = set().union(*facts.values()) if facts else None
        records.append(record(q, lang, query, ctx, ans, verdict, splits[q["id"]], relevant, qid, assistant.k))
    prices = models.get("prices") or {}
    summary = {lang: summarize_answers([r for r in records if r["lang"] == lang],
                                       prices.get(models["generator"]["model"]),
                                       prices.get(models["judge"]["model"]) if judge else None)
               for lang in langs}
    run = {
        "format": 1, "name": args.name, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(elapsed, 1), "git": git_state(),
        "setup": {"chunking": {"variant": variant, "file": path.as_posix()}, "retriever": assistant.retriever.kind,
                  "retrieval": retrieval_config(), "generator": models["generator"],
                  "judge": models["judge"] if judge else None, "prompts_sha256": text_sha256(PROMPTS_CONFIG),
                  "agent_sha256": text_sha256(AGENT_CONFIG),
                  "golden": {"file": cfg["golden"], "sha256": text_sha256(cfg["golden"])}},
        "eval": {"set": args.set, "version_cut": assistant.generator.cut_versions, "split": args.split, "langs": langs, "questions": len(chosen), "versions": args.versions,
                 "only": args.only, "gate": assistant.refuse_below, "sources": assistant.k,
                 "second_chance": assistant.second,
                 "agent": {"route": assistant.route, "guard": assistant.guard, "searches": assistant.agent.searches,
                           "per_search": assistant.agent.per_search,
                           "multi_hop": [p.pattern for p in assistant.multi_hop.patterns]} if assistant.agent else None},
        "summary": summary,
        "results": records,
    }
    save_run(run, cfg["answers_last"])
    if target:
        save_run(run, target)
    for lang in langs:
        print(f"\n{lang}:")
        print_summary(summary[lang])
    print(f"\n{len(records)} answers in {elapsed:.0f} s; saved to "
          f"{', '.join(str(p) for p in (cfg['answers_last'], target) if p)}")
    if target and run["git"] and run["git"]["dirty"]:
        print("WARN the code has uncommitted changes: the commit in the run does not fully describe it")


if __name__ == "__main__":
    main()
