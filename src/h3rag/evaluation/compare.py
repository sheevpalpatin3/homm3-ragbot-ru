"""Is run B better than run A? Paired differences per question, with a bootstrap interval.

    uv run python -m h3rag.evaluation.compare baseline struct_rows
    uv run python -m h3rag.evaluation.compare 0 last --lang en --split test --metrics recall@10,ndcg@10

Queries are paired by (question id, language); only queries scored in both runs
count. Δ is the mean of B - A; the interval is the 2.5–97.5 percentile of that
mean over bootstrap resamples of the queries: when it holds 0, the difference
may be noise. "better / worse" counts the queries where the metric went up / down.
"""
import argparse
import sys

from h3rag.config import load_config
from h3rag.evaluation.metrics import question_scores
from h3rag.evaluation.report import EVAL_CONFIG, fmt, markdown, select
from h3rag.evaluation.runs import load_run, resolve
from h3rag.evaluation.stats import paired_bootstrap

METRICS = ["recall@5", "recall@10", "mrr@10", "ndcg@10"]


def comparable(run_a, run_b):
    """Warnings when the runs were scored against different labels or different texts.

    Texts are compared by their fingerprint; runs recorded before it existed
    fall back to the normalized files, whose metadata may differ with equal texts.
    """
    a, b = run_a["setup"], run_b["setup"]
    if a.get("texts_sha256") and b.get("texts_sha256"):
        texts = ("texts_sha256", "corpus texts")
    else:
        texts = ("corpus", "normalized corpus")
    warnings = []
    for key, what in (("golden", "golden set"), texts):
        if a.get(key) != b.get(key):
            warnings.append(f"the runs used a different {what}: differences may come from the labels, not the search")
    return warnings


def compare(run_a, run_b, metrics, lang=None, split=None, samples=10000, seed=0):
    """Rows [metric, group, n, A, B, Δ, interval, better / worse] for all queries and each category."""
    a_rows = {(r["qid"], r["lang"]): r for r in select(run_a["results"], lang=lang, split=split)}
    pairs = [(a_rows[(r["qid"], r["lang"])], r) for r in select(run_b["results"], lang=lang, split=split)
             if (r["qid"], r["lang"]) in a_rows]
    groups = {"all": pairs}
    for pa, pb in pairs:
        groups.setdefault(pa["category"], []).append((pa, pb))
    rows = []
    for metric in metrics:
        for group, items in groups.items():
            values = [(question_scores(pa, run_a["eval"]["k"], run_a["eval"]["mrr_k"]).get(metric),
                       question_scores(pb, run_b["eval"]["k"], run_b["eval"]["mrr_k"]).get(metric))
                      for pa, pb in items]
            values = [(x, y) for x, y in values if x is not None and y is not None]
            res = paired_bootstrap([x for x, _ in values], [y for _, y in values], samples, seed)
            if res:
                rows.append([metric, group, res["n"], fmt(res["a"]), fmt(res["b"]), f"{res['delta']:+.3f}",
                             f"[{res['low']:+.3f}, {res['high']:+.3f}]", f"{res['better']} / {res['worse']}"])
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare two evaluation runs question by question")
    parser.add_argument("a", help="run A: a number, a name, 'last' or a path")
    parser.add_argument("b", help="run B")
    parser.add_argument("--lang", default="ru", help="query language (default ru)")
    parser.add_argument("--split", choices=["dev", "test"], help="only this split")
    parser.add_argument("--metrics", help="comma-separated (default: " + ",".join(METRICS) + ")")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config(EVAL_CONFIG)
    path_a, path_b = (resolve(ref, cfg["runs_dir"], cfg["last"]) for ref in (args.a, args.b))
    run_a, run_b = load_run(path_a), load_run(path_b)
    metrics = args.metrics.split(",") if args.metrics else METRICS
    boot = cfg["bootstrap"]
    rows = compare(run_a, run_b, metrics, args.lang, args.split, boot["samples"], boot["seed"])
    where = ", ".join(x for x in (args.lang, args.split) if x)
    print(f"A = {path_a.stem}, B = {path_b.stem}; {where}\n")
    for warning in comparable(run_a, run_b):
        print("WARN", warning)
    print(markdown(["metric", "group", "n", "A", "B", "Δ", "95% interval", "better / worse"], rows))


if __name__ == "__main__":
    main()
