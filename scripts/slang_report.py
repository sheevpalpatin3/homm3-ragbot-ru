"""Numbers: how the query side takes the player set.

    uv run python scripts/slang_report.py last                 # one run: player and typo against ru
    uv run python scripts/slang_report.py last --base 044      # and each language against a base run
    uv run python scripts/slang_report.py last --split dev     # the dev part only (decisions are made there)

On the questions that have variants (eval/golden/player.yaml):
- entities: the share of a question's labeled entities that today's entity
  matcher finds in its ru / player / typo text (no search, no model);
- search: recall@5, all facts in the top 5 (complete@5) and nDCG@5 per language,
  and the gap of player and typo to ru on the same questions — paired, with a
  bootstrap interval (the gap is what the golden set does not see);
- with --base: each language against the same language of the base run.
"""
import argparse
import sys

from h3rag.chunk.run import CONFIG_PATH as CHUNKING_CONFIG
from h3rag.config import load_config
from h3rag.evaluation.golden import base_id, load_questions, query_variants
from h3rag.evaluation.metrics import question_scores
from h3rag.evaluation.runs import load_run, resolve
from h3rag.evaluation.stats import paired_bootstrap
from h3rag.jsonl import read_jsonl
from h3rag.retrieve.entities import EntityMatcher, common_terms

EVAL_CONFIG = "configs/eval.yaml"
RETRIEVAL_CONFIG = "configs/retrieval.yaml"
LANGS = ["ru", "player", "typo"]
METRICS = ["recall@5", "complete@5", "ndcg@5"]


def build_matcher(cfg):
    try:
        from h3rag.pipeline import entity_matcher  # the pipeline's own, once it has one
        return entity_matcher(cfg)[0]
    except ImportError:
        texts = [d["text"] for p in load_config(CHUNKING_CONFIG)["inputs"] for d in read_jsonl(p)]
        return EntityMatcher(list(read_jsonl(cfg["entities_file"])), set(cfg["entity_types"]),
                             common_terms(texts, cfg["entity_common_share"]))


def fmt(x):
    return f"{x:.3f}" if x is not None else "—"


def table(paths, cfg, split):
    """One row per run: recall@5 and nDCG@5 of ru, player and typo on the questions with variants."""
    print(f"{'run':34} " + " ".join(f"{lang + ' ' + m.split('@')[0][:4]:>12}" for lang in LANGS for m in
                                    ("recall@5", "ndcg@5")))
    for path in paths:
        run = load_run(resolve(path, cfg["runs_dir"], cfg["last"]))
        k, mrr_k = run["eval"]["k"], run["eval"]["mrr_k"]
        bases = {base_id(r["qid"]) for r in run["results"] if r["lang"] == "player"
                 and (not split or r["split"] == split)}
        cells = []
        for lang in LANGS:
            for metric in ("recall@5", "ndcg@5"):
                vals = [question_scores(r, k, mrr_k).get(metric) for r in run["results"]
                        if r["lang"] == lang and base_id(r["qid"]) in bases]
                vals = [v for v in vals if v is not None]
                cells.append(f"{sum(vals) / len(vals):>12.3f}" if vals else f"{'—':>12}")
        print(f"{str(path)[-34:]:34} " + " ".join(cells))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="The player set against the canonical questions")
    parser.add_argument("run", nargs="+", help="a run; with --table, several")
    parser.add_argument("--base", help="a base run: each language against the same language of it")
    parser.add_argument("--split", choices=["dev", "test"], help="one split only")
    parser.add_argument("--no-entities", action="store_true", help="skip the matcher (it loads the corpus)")
    parser.add_argument("--table", action="store_true", help="one row per run, no intervals (an ablation)")
    args = parser.parse_args()
    cfg = load_config(EVAL_CONFIG)
    if args.table:
        return table(args.run, cfg, args.split)
    args.run = args.run[0]
    run = load_run(resolve(args.run, cfg["runs_dir"], cfg["last"]))
    k, mrr_k = run["eval"]["k"], run["eval"]["mrr_k"]
    by = {(r["qid"], r["lang"]): r for r in run["results"]}
    qids = sorted({r["qid"] for r in run["results"] if r["lang"] == "player"
                   and (not args.split or r["split"] == args.split)})  # q003, q003~2, ...: every formulation
    bases = sorted({base_id(q) for q in qids})
    if not qids:
        raise SystemExit("the run has no player queries: is eval/golden/player.yaml in place?")
    print(f"{run.get('name') or args.run}: {len(bases)} questions with variants, {len(qids)} player formulations"
          + (f", split {args.split}" if args.split else ""))

    if not args.no_entities:
        rcfg = load_config(RETRIEVAL_CONFIG)
        matcher = build_matcher(rcfg)
        types = set(rcfg["entity_types"])
        questions = {q["id"]: q for q in load_questions(cfg)}
        fields = {lang: cfg["queries"][lang] for lang in LANGS}
        print("\nentities found (labeled entities of matcher types):")
        for lang in LANGS:
            found = total = 0
            for qid in bases:
                q = questions[qid]
                labeled = {e for e in q.get("entities") or [] if e.split(":")[0] in types}
                if not labeled or fields[lang] not in q:
                    continue
                for _, text in query_variants(q, fields[lang]):
                    hit = set(matcher.find(text, limit=10))
                    found += len(labeled & hit)
                    total += len(labeled)
            print(f"  {lang:7} {found}/{total} = {found / total:.3f}" if total else f"  {lang:7} —")

    print("\nsearch (same questions):")
    print(f"  {'metric':11} " + " ".join(f"{lang:>8}" for lang in LANGS) + "   player−ru            typo−ru")
    for metric in METRICS:
        means = {}
        for lang in LANGS:
            ids = bases if lang == "ru" else [r["qid"] for r in run["results"] if r["lang"] == lang
                                              and base_id(r["qid"]) in bases]
            vals = [question_scores(by[(q, lang)], k, mrr_k).get(metric) for q in ids if (q, lang) in by]
            vals = [v for v in vals if v is not None]
            means[lang] = sum(vals) / len(vals) if vals else None
        gaps = []
        for lang in ("player", "typo"):
            ids = [r["qid"] for r in run["results"] if r["lang"] == lang and base_id(r["qid"]) in bases]
            pairs = [(question_scores(by[(base_id(q), "ru")], k, mrr_k).get(metric),
                      question_scores(by[(q, lang)], k, mrr_k).get(metric)) for q in ids
                     if (base_id(q), "ru") in by]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            st = paired_bootstrap([a for a, _ in pairs], [b for _, b in pairs])
            gaps.append(f"{st['delta']:+.3f} [{st['low']:+.3f}, {st['high']:+.3f}]" if st else "—")
        print(f"  {metric:11} " + " ".join(f"{fmt(means[lang]):>8}" for lang in LANGS) + "   " + "   ".join(gaps))

    if args.base:
        base = load_run(resolve(args.base, cfg["runs_dir"], cfg["last"]))
        bby = {(r["qid"], r["lang"]): r for r in base["results"]}
        print(f"\nagainst {base.get('name') or args.base} (same language, same questions):")
        for lang in LANGS + ["ru-all", "en-all"]:
            code = lang.split("-")[0]
            ids = ([r["qid"] for r in run["results"] if r["lang"] == code and base_id(r["qid"]) in bases]
                   if lang in LANGS else sorted({r["qid"] for r in run["results"] if r["lang"] == code
                                                 and (not args.split or r["split"] == args.split)}))
            for metric in METRICS:
                pairs = [(question_scores(bby[(q, code)], k, mrr_k).get(metric),
                          question_scores(by[(q, code)], k, mrr_k).get(metric)) for q in ids
                         if (q, code) in by and (q, code) in bby]
                pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                st = paired_bootstrap([a for a, _ in pairs], [b for _, b in pairs])
                if st:
                    print(f"  {lang:7} {metric:11} {st['a']:.3f} -> {st['b']:.3f}  {st['delta']:+.3f} "
                          f"[{st['low']:+.3f}, {st['high']:+.3f}]  better {st['better']} / worse {st['worse']} (n={st['n']})")


if __name__ == "__main__":
    main()
