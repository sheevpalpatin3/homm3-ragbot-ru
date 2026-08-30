"""Retrieval metrics over facts, computed from ranks.

A question needs one or more facts. A fact is found at the rank of the first
retrieved chunk relevant to it (1-based), or not found (None). Every metric is
a function of these ranks, so a run that stores them can be re-scored for any k
without searching again. The scores do not depend on how many chunks hold the
same fact: rows, whole tables and cards repeat facts on purpose, and a second
chunk with an already found fact earns nothing.

recall@k     share of the question's facts found in the top k
complete@k   1 when every fact is in the top k (what a multi-fact answer needs)
mrr@k        1 / rank of the first fact found, 0 past k
ndcg@k       a fact found at rank r gains 1 / log2(r + 1); the ideal puts the n
             facts at ranks 1..n (n at most k). A chunk that holds two facts
             beats that ideal, so the value is capped at 1.

Questions labeled with the rule of the other version (a question about version
A has version B's rule as other-version evidence) also get, for every k:
other_version@k        1 when a chunk with the other version's rule, and without
                       this version's one, is in the top k
other_version_first@k  1 when such a chunk comes before every relevant chunk
"""
from collections import Counter, defaultdict
from math import ceil, log2


def first_rank(ranking, ids):
    """1-based rank of the first chunk id of `ids` in the ranking, None if there is none."""
    return next((i for i, chunk_id in enumerate(ranking, 1) if chunk_id in ids), None)


def _within(rank, k):
    return rank is not None and rank <= k


def recall(ranks, k):
    return sum(_within(r, k) for r in ranks) / len(ranks)


def complete(ranks, k):
    return float(all(_within(r, k) for r in ranks))


def mrr(ranks, k):
    found = [r for r in ranks if _within(r, k)]
    return 1 / min(found) if found else 0.0


def ndcg(ranks, k):
    dcg = sum(1 / log2(r + 1) for r in ranks if _within(r, k))
    ideal = sum(1 / log2(i + 1) for i in range(1, min(len(ranks), k) + 1))
    return min(1.0, dcg / ideal)


def question_scores(result, ks, mrr_k):
    """Every metric of one searched query, {"recall@5": 1.0, ...}; {} when it has no facts."""
    ranks = list(result["fact_ranks"].values())
    if not ranks:
        return {}
    scores = {f"mrr@{mrr_k}": mrr(ranks, mrr_k)}
    for k in ks:
        scores[f"recall@{k}"] = recall(ranks, k)
        scores[f"complete@{k}"] = complete(ranks, k)
        scores[f"ndcg@{k}"] = ndcg(ranks, k)
    if "other_version_rank" in result:
        other = result["other_version_rank"]
        first = min((r for r in ranks if r is not None), default=None)
        for k in ks:
            scores[f"other_version@{k}"] = float(_within(other, k))
            scores[f"other_version_first@{k}"] = float(_within(other, k) and (first is None or other < first))
    return scores


def mean_scores(results, ks, mrr_k):
    """({metric: mean}, {metric: how many results have it}) over a list of results."""
    sums, counts = defaultdict(float), Counter()
    for result in results:
        for name, value in question_scores(result, ks, mrr_k).items():
            sums[name] += value
            counts[name] += 1
    return {name: sums[name] / counts[name] for name in sums}, counts


def summarize(results, ks, mrr_k, by="category"):
    """{"all": {...}, <group>: {...}}: n (questions with facts), n_other_version and metric means."""
    groups = {"all": results}
    for result in results:
        groups.setdefault(result[by], []).append(result)
    out = {}
    for name, rows in groups.items():
        means, counts = mean_scores(rows, ks, mrr_k)
        out[name] = {"n": counts[f"mrr@{mrr_k}"], "n_other_version": counts[f"other_version@{ks[0]}"], **means}
    return out


def percentile(values, p):
    """Nearest-rank percentile."""
    values = sorted(values)
    return values[max(0, ceil(len(values) * p / 100) - 1)] if values else None


def latency(results):
    """Percentiles of the search time; under "steps", the same for each step the retriever timed (stages_ms)."""
    ms = [r["latency_ms"] for r in results]
    if not ms:
        return {}
    out = {"n": len(ms), "p50": percentile(ms, 50), "p95": percentile(ms, 95),
           "mean": round(sum(ms) / len(ms), 1), "max": max(ms)}
    steps = {}
    for r in results:
        for step, value in (r.get("stages_ms") or {}).items():
            steps.setdefault(step, []).append(value)
    if steps:
        out["steps"] = {step: {"p50": percentile(v, 50), "p95": percentile(v, 95), "mean": round(sum(v) / len(v), 1)}
                        for step, v in steps.items()}
    return out
