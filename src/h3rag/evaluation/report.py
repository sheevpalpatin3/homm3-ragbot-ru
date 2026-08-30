"""Tables from run files: the experiment table for the README, a run by category, misses.

    uv run python -m h3rag.evaluation.report                          # every named run, a row each
    uv run python -m h3rag.evaluation.report --runs baseline last     # chosen runs
    uv run python -m h3rag.evaluation.report --by-category baseline   # one run, a row per category
    uv run python -m h3rag.evaluation.report --misses baseline --k 5  # queries with a fact past k

Filters: --lang en (default ru), --split dev|test, --category numeric.
--metrics recall@5,ndcg@10 picks the columns; --out file.md also writes the table.
A run is named by its number ("0", "003"), its name ("baseline"), "last" or a path.
"""
import argparse
import sys

from h3rag.config import load_config
from h3rag.evaluation.metrics import latency, mean_scores, summarize
from h3rag.evaluation.runs import load_run, numbered_runs, resolve

EVAL_CONFIG = "configs/eval.yaml"
METRICS = ["recall@5", "recall@10", "mrr@10", "ndcg@10", "complete@10", "recall@50"]


def select(results, lang=None, split=None, category=None):
    return [r for r in results
            if (lang is None or r["lang"] == lang) and (split is None or r["split"] == split)
            and (category is None or r["category"] == category)]


def fmt(value):
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def fmt_ms(value):
    return "—" if value is None else f"{value:.0f}"


def markdown(header, rows):
    cells = [[str(c) for c in row] for row in [header, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]

    def line(row):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |"
    return "\n".join([line(cells[0]), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
                     + [line(row) for row in cells[1:]])


def run_scores(run, results):
    return mean_scores(results, run["eval"]["k"], run["eval"]["mrr_k"])


def runs_table(runs, metrics, **filters):
    """A row per run: what was searched how, and the means of the chosen metrics."""
    header = ["run", "chunking", "retriever", "n", *metrics, "p50 ms", "p95 ms"]
    rows = []
    for name, run in runs:
        results = select(run["results"], **filters)
        means, counts = run_scores(run, results)
        lat = latency(results)
        rows.append([name, run["setup"]["chunking"]["variant"], run["setup"]["retriever"]["kind"],
                     counts[f"mrr@{run['eval']['mrr_k']}"], *[fmt(means.get(m)) for m in metrics],
                     fmt_ms(lat.get("p50")), fmt_ms(lat.get("p95"))])
    return markdown(header, rows)


def category_table(run, metrics, lang=None, split=None):
    """A row per category of one run (categories without facts, like no_answer, are left out)."""
    summary = summarize(select(run["results"], lang=lang, split=split), run["eval"]["k"], run["eval"]["mrr_k"])
    rows = [[name, s["n"], *[fmt(s.get(m)) for m in metrics]] for name, s in summary.items() if s["n"]]
    return markdown(["category", "n", *metrics], rows)


def other_version_line(run, lang=None, split=None, k=5):
    means, counts = run_scores(run, select(run["results"], lang=lang, split=split))
    n = counts[f"other_version@{k}"]
    if not n:
        return None
    return (f"other version ({n} queries with the other version's rule labeled): in top {k} "
            f"{means[f'other_version@{k}']:.3f}, before the answer {means[f'other_version_first@{k}']:.3f}")


def unscored_line(run, lang=None, split=None):
    results = select(run["results"], lang=lang, split=split)
    n = sum(not r["fact_ranks"] for r in results)
    return f"{n} of {len(results)} queries have no facts (no_answer): not scored here" if n else None


def latency_line(run, lang=None, split=None):
    lat = latency(select(run["results"], lang=lang, split=split))
    if not lat:
        return None
    steps = "".join(f"; {step} p50 {fmt_ms(s['p50'])} ms, p95 {fmt_ms(s['p95'])} ms"
                    for step, s in lat.get("steps", {}).items())
    return (f"latency: p50 {fmt_ms(lat['p50'])} ms, p95 {fmt_ms(lat['p95'])} ms, max {fmt_ms(lat['max'])} ms "
            f"({lat['n']} queries){steps}")


def found_at(ranks, depth):
    """Where the facts were found: "rank 3" for a single fact, "A 11, B >100" for named ones."""
    def where(rank):
        return str(rank) if rank is not None else f">{depth}"
    if list(ranks) == ["-"]:
        return f"rank {where(ranks['-'])}"
    return ", ".join(f"{fact} {where(rank)}" for fact, rank in ranks.items())


def misses(run, k, **filters):
    """Queries with a fact past rank k: where each fact was found and what came first instead."""
    depth = max(run["eval"]["k"])
    out = []
    for r in select(run["results"], **filters):
        ranks = r["fact_ranks"]
        if not ranks or all(x is not None and x <= k for x in ranks.values()):
            continue
        top = ", ".join(chunk_id for chunk_id, _ in r["top"][:3])
        out.append(f"{r['qid']} [{r['category']}, {r['lang']}] {r['query']}\n"
                   f"    found at: {found_at(ranks, depth)}\n    top 3: {top}")
    return "\n".join(out) if out else f"no query has a fact past rank {k}"


def main():
    parser = argparse.ArgumentParser(description="Tables from evaluation runs")
    parser.add_argument("--runs", nargs="*", help="runs to show (default: every named run)")
    parser.add_argument("--by-category", metavar="RUN", help="one run, a row per category")
    parser.add_argument("--misses", metavar="RUN", help="one run, the queries with a fact past --k")
    parser.add_argument("--k", type=int, default=10, help="cutoff for --misses (default 10)")
    parser.add_argument("--lang", default="ru", help="query language (default ru)")
    parser.add_argument("--split", choices=["dev", "test"], help="only this split")
    parser.add_argument("--category", help="only this category")
    parser.add_argument("--metrics", help="comma-separated columns (default: " + ",".join(METRICS) + ")")
    parser.add_argument("--out", help="also write the output to this file")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config(EVAL_CONFIG)
    metrics = args.metrics.split(",") if args.metrics else METRICS
    filters = {"lang": args.lang, "split": args.split, "category": args.category}
    where = ", ".join(f"{k} {v}" for k, v in filters.items() if v)

    if args.by_category or args.misses:
        path = resolve(args.by_category or args.misses, cfg["runs_dir"], cfg["last"])
        run = load_run(path)
        if args.by_category:
            title = f"{path.stem}: {where}"
            text = category_table(run, metrics, lang=args.lang, split=args.split)
        else:
            title = f"{path.stem}: queries with a fact past rank {args.k}; {where}"
            text = misses(run, args.k, **filters)
    else:
        paths = [resolve(ref, cfg["runs_dir"], cfg["last"]) for ref in args.runs] if args.runs \
            else [p for p, _ in numbered_runs(cfg["runs_dir"])]
        if not paths:
            raise SystemExit(f"no named runs in {cfg['runs_dir']}: make eval NAME=<name> saves one")
        title = f"{len(paths)} runs: {where}"
        text = runs_table([(p.stem, load_run(p)) for p in paths], metrics, **filters)
    print(title + "\n\n" + text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(title + "\n\n" + text + "\n")


if __name__ == "__main__":
    main()
