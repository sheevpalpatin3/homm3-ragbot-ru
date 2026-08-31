"""Tables from answer runs: the summary, a refusal gate replayed, the failures to read, two runs compared.

    uv run python -m h3rag.evaluation.answer_report RUN                         # the summary by language
    uv run python -m h3rag.evaluation.answer_report RUN --gate ru=0.1,en=0.02   # as if the gate had refused
    uv run python -m h3rag.evaluation.answer_report RUN --failures              # what went wrong, answer by answer
    uv run python -m h3rag.evaluation.answer_report RUN --base BASE             # RUN against BASE, query by query

A run is named by its number, its name, "last" or a path (eval/answers). The
gate replay needs no model calls: every record keeps the best reranker score
of its sources, and a gated record becomes a refusal without an answer. The
comparison pairs the queries both runs answered (question id and language) and
puts a paired bootstrap interval on each difference (configs/eval.yaml bootstrap).
"""
import argparse
import sys

from h3rag.config import load_config
from h3rag.evaluation.answers import inexact, judged, summarize_answers
from h3rag.evaluation.report import fmt, markdown, select
from h3rag.evaluation.runs import load_run, resolve
from h3rag.evaluation.stats import paired_bootstrap

EVAL_CONFIG = "configs/eval.yaml"
SCORES = ["correct", "partial", "incorrect", "faithful", "inexact", "checkable", "false_refusal", "cited_relevant",
          "context_relevant", "mixes_versions", "expect_found", "quotes_found"]


def gate(records, thresholds):
    """The records as the refusal gate would have left them: below the threshold of their language, a refusal."""
    out = []
    for r in records:
        limit = thresholds.get(r["lang"])
        if limit is not None and r["best_rerank"] is not None and r["best_rerank"] < limit:
            r = {**r, "gated": True, "refusal": True, "answer": "NO_ANSWER", "citations": [], "invalid_citations": [],
                 "checkable": False, "cited_relevant": False if r["cited_relevant"] is not None else None,
                 "gen": None, "judge": None, "quotes": [], "second": None}
        out.append(r)
    return out


def print_summary(summary):
    a, na, t = summary["answerable"], summary["no_answer"], summary["timing"]
    print(markdown(["group", "n", *SCORES],
                   [["answerable", a["n"], *[fmt(a.get(s)) for s in SCORES]]]
                   + [[c, s["n"], *[fmt(s.get(m)) for m in SCORES]] for c, s in summary["by_category"].items()]))
    print(f"\nno_answer: {na['n']} queries; refused {fmt(na['refused'])} (by the gate {fmt(na['gated'])}); "
          f"declined in words without the marker {fmt(na['declined_unmarked'])}; faithful {fmt(na['faithful'])}")
    if a["second_ran"] or na["second_ran"]:
        print(f"second chance: ran on {a['second_ran']} answerable queries, answered {a['second_answered']}; "
              f"on {na['second_ran']} no_answer queries, answered {na['second_answered']}; "
              f"p50 +{t['second_ms']} ms, ${t['second_cost_usd']}")
    if a["agent_ran"] or na["agent_ran"]:
        for name, s in (("answerable", a), ("no_answer", na)):
            print(f"agent, {name}: answered {s['agent_ran']} queries, searched on {s['agent_searched']} "
                  f"({s['searches']} searches), overruled by the guard {s['agent_guarded']}, "
                  f"answered after a plain refusal {s['agent_answered_after']}")
    if a["judge_errors"]:
        print(f"WARN {a['judge_errors']} judge replies were not valid JSON twice")
    for role in ("generator", "judge"):
        u = summary[role]
        if u["calls"] or u["cached"]:
            print(f"{role}: {u['calls']} calls made now, {u['cached']} from the cache; tokens in {u['input_tokens']} "
                  f"(+{u['cache_creation_input_tokens']} cache write, {u['cache_read_input_tokens']} cache read), "
                  f"out {u['output_tokens']}; list price of the run ${u['cost_usd']}; p50 {u['p50_ms']} ms, "
                  f"p95 {u['p95_ms']} ms")
    if t["n"]:
        print(f"per answer: after retrieval p50 {t['p50_ms']} ms, p95 {t['p95_ms']} ms; with it p50 "
              f"{t['p50_total_ms']} ms, p95 {t['p95_total_ms']} ms; generator ${t['cost_per_answer']}"
              + (f"; the agent on {fmt(t['agent_share'])}, searched on {fmt(t['searched_share'])}"
                 if t["agent_share"] else ""))


def failures(records):
    """Answers worth reading: refused with an answer to give, incorrect, unfaithful, mixing versions, unrefused no_answer."""
    out = []
    for r in records:
        v = r.get("judge") or {}
        why = []
        if r["category"] != "no_answer":
            if r["refusal"]:
                why.append("refused")
            if v.get("correct") in ("incorrect", "partial"):
                why.append(v["correct"])
            if v.get("faithful") is False:
                why.append("unfaithful: " + "; ".join(v.get("unsupported") or []))
            if v.get("mixes_versions"):
                why.append("mixes versions")
            if r.get("expect_found") is False and not r["refusal"]:
                why.append("an expected number missing")
            if not r["refusal"] and not r["checkable"]:
                why.append("no checkable citation")
        elif not r["refusal"]:
            why.append("answered a no_answer question" + (" (declined in words)" if v.get("declines") else ""))
        if why and r.get("second"):
            why.append("after the second chance" + (f" (searched: {r['second']['query']})" if r["second"]["query"] else ""))
        if why and r.get("agent"):
            why.append("by the agent" + "".join(f" (searched: {s['query']})" for s in r["agent"]["searches"])
                       + (" (its answer overruled by the guard)" if r["agent"].get("guarded") else ""))
        if why:
            out.append((r, why))
    return out


def per_query(r):
    """The values of a record the comparison pairs: None where a value does not apply."""
    answerable = r["category"] != "no_answer"
    correct = None
    if answerable and (r["refusal"] or judged(r)):
        correct = not r["refusal"] and r["judge"]["correct"] == "correct"
    return {"correct": correct,
            "false_refusal": r["refusal"] if answerable else None,
            "faithful": r["judge"]["faithful"] if judged(r) and not r["refusal"] else None,
            "inexact": inexact(r) if answerable else None,
            "expect_found": r.get("expect_found"),  # the synthetic sets: the answer checked by code
            "refused (no_answer)": r["refusal"] if not answerable else None}


def compare(base, run, boot):
    """Rows of a paired comparison of run against base on the queries both have."""
    a = {(r["qid"], r["lang"]): per_query(r) for r in base}
    b = {(r["qid"], r["lang"]): per_query(r) for r in run}
    rows = []
    for name in ("correct", "false_refusal", "faithful", "inexact", "expect_found", "refused (no_answer)"):
        pairs = [(a[key][name], b[key][name]) for key in a.keys() & b.keys()
                 if a[key][name] is not None and b[key][name] is not None]
        res = paired_bootstrap([x for x, _ in pairs], [y for _, y in pairs], boot["samples"], boot["seed"])
        rows.append([name, len(pairs)] + (["—"] * 5 if res is None else
                    [fmt(res["a"]), fmt(res["b"]), f"{res['delta']:+.3f} [{res['low']:+.3f}, {res['high']:+.3f}]",
                     res["better"], res["worse"]]))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Tables from answer runs")
    parser.add_argument("run", help="a number, a name, 'last' or a path")
    parser.add_argument("--gate", help="replay a refusal gate: lang=threshold, comma-separated (ru=0.1,en=0.02)")
    parser.add_argument("--failures", action="store_true", help="list the failed answers")
    parser.add_argument("--split", choices=["dev", "test"], help="only this split")
    parser.add_argument("--base", help="compare the run against this one, query by query")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config(EVAL_CONFIG)
    path = resolve(args.run, cfg["answers_dir"], cfg["answers_last"])
    run = load_run(path)
    records = select(run["results"], split=args.split)
    if args.gate:
        thresholds = {lang: float(t) for lang, t in (part.split("=") for part in args.gate.split(","))}
        records = gate(records, thresholds)
    if args.base:
        base_path = resolve(args.base, cfg["answers_dir"], cfg["answers_last"])
        base = select(load_run(base_path)["results"], split=args.split)
        for lang in run["eval"]["langs"]:
            print(f"\n{path.stem} against {base_path.stem}, {lang}{', ' + args.split if args.split else ''}:")
            print(markdown(["value", "pairs", "base", "run", "difference [95%]", "up", "down"],
                           compare([r for r in base if r["lang"] == lang], [r for r in records if r["lang"] == lang],
                                   cfg["bootstrap"])))
        return
    models = load_config("configs/models.yaml")
    prices = models.get("prices") or {}
    gen_model = (run["setup"].get("generator") or {}).get("model")
    judge_model = (run["setup"].get("judge") or {}).get("model")
    for lang in run["eval"]["langs"]:
        rows = [r for r in records if r["lang"] == lang]
        print(f"\n{path.stem}, {lang}{', gate ' + args.gate if args.gate else ''}"
              f"{', ' + args.split if args.split else ''}:")
        if args.failures:
            for r, why in failures(rows):
                print(f"\n{r['qid']} [{r['category']}] {r['query']}\n  {' | '.join(why)}\n  "
                      + r["answer"].strip().replace("\n", "\n  "))
        else:
            print_summary(summarize_answers(rows, prices.get(gen_model), prices.get(judge_model)))


if __name__ == "__main__":
    main()
