"""Answer metrics: refusals, citations, quotes, faithfulness, correctness, version mixing, time, tokens and cost.

One record per (question, query language), built by answer_run.py. Code-made
fields: refusal, citations, checkable (a cited source with a page or a URL),
cited_relevant / context_relevant (a cited / given source holds a golden fact),
quotes (the phrases the answer rests on, each found in its source or
not), second (the second chance after a refusal, when it ran), agent
(the model's own searches and further turns, when the agent answered).
Judge-made fields under "judge": faithful, correct, mixes_versions, declines.
A question with `expect` (the synthetic set: its answer computed by
code) is also checked by code: expect_found, every expected number is in the answer;
with `expect_names` (the hops set), one name of each group is there too.

Answerable questions (they have facts) and no_answer questions are scored
apart: an answerable one should be answered correctly and faithfully, with a
checkable citation; a no_answer one should be refused, after the second chance too.
"""
import re

from h3rag.evaluation.metrics import percentile
from h3rag.generate.answer import CITATION_RE

TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def fold(text):
    return text.lower().replace("ё", "е")


def name_pattern(name):
    """A pattern for a Russian name in any case form, over folded text: each word by its stem, then any ending;
    the words apart by spaces or a hyphen (not a comma: "вампиры, магическая гильдия" is a list, not a name)."""
    parts = []
    for word in re.findall(r"\w+", fold(name)):
        cut = 2 if len(word) >= 7 else 1 if len(word) >= 4 else 0
        parts.append(re.escape(word[:len(word) - cut]) + r"\w*")
    return re.compile(r"(?<!\w)" + r"[\s-]+".join(parts))


def expect_found(answer, expect=(), names=()):
    """Whether every number of `expect` is in the answer as a number of its own (a citation [n] is not one),
    and each group of `names` has one of its names there."""
    found = {int(n) for n in re.findall(r"\d+", CITATION_RE.sub(" ", answer))}
    text = fold(answer)
    return all(n in found for n in expect) and all(any(name_pattern(n).search(text) for n in group) for group in names)


def expected(q, lang, ans):
    """The check of an answer the set computed by code (expect_found), or None: nothing to check. The names
    are Russian: an English answer translates them, so it is checked by its numbers only."""
    names = q.get("expect_names") if lang != "en" else None
    if not q.get("expect") and not names:
        return None
    return not ans["refusal"] and expect_found(ans["answer"], q.get("expect") or (), names or ())


def _share(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def judged(r):
    return bool(r.get("judge")) and "error" not in r["judge"]


def inexact(r):
    """An answer the judge faults: a claim the sources do not hold, a key fact missing or wrong (None: not judged)."""
    if r["refusal"] or not judged(r):
        return None
    return not r["judge"]["faithful"] or r["judge"]["correct"] != "correct"


def calls(r):
    """The model's calls of a record: the answer, the second chance's, the agent's further turns."""
    second = (r.get("second") or {}).get("gen")
    return [c for c in (r.get("gen"), second, *((r.get("agent") or {}).get("calls") or [])) if c]


def searches(r):
    return (r.get("agent") or {}).get("searches") or []


def answer_ms(r):
    """What the answer took after retrieval: the model's calls, the second chance's search and the agent's
    searches (None: gated)."""
    if not r.get("gen"):
        return None
    second = r.get("second") or {}
    return (sum(c.get("ms") or 0 for c in calls(r)) + (second.get("retrieve_ms") or 0)
            + sum(s["retrieve_ms"] for s in searches(r)))


def agent_counts(records):
    """How often the agent answered, searched (and how many times), was overruled by the guard, and answered
    where the plain path had refused (route refusal)."""
    ran = [r for r in records if r.get("agent")]
    return {"agent_ran": len(ran), "agent_searched": sum(1 for r in ran if searches(r)),
            "searches": sum(len(searches(r)) for r in ran),
            "agent_guarded": sum(1 for r in ran if r["agent"].get("guarded")),
            "agent_answered_after": sum(1 for r in ran if r["agent"].get("after") and not r["refusal"])}


def answerable_scores(records):
    answered = [r for r in records if not r["refusal"]]
    graded = [r for r in answered if judged(r)]
    versioned = [r for r in graded if r.get("asked_version") and r["judge"]["mixes_versions"] is not None]
    quotes = [q for r in answered for q in r.get("quotes") or []]

    def verdict(r):
        return r["judge"]["correct"] if judged(r) else None
    scored = [r for r in records if r["refusal"] or verdict(r)]  # refusals count as not correct
    return {
        "n": len(records),
        "false_refusal": _share([r["refusal"] for r in records]),
        "correct": _share([verdict(r) == "correct" for r in scored]) if scored else None,
        "partial": _share([verdict(r) == "partial" for r in scored]) if scored else None,
        "incorrect": _share([verdict(r) == "incorrect" for r in scored]) if scored else None,
        "faithful": _share([r["judge"]["faithful"] for r in graded]),
        "inexact": _share([inexact(r) for r in answered]),
        "checkable": _share([r["checkable"] for r in answered]),
        "invalid_citation": _share([bool(r["invalid_citations"]) for r in answered]),
        "cited_relevant": _share([r["cited_relevant"] for r in answered]),
        "context_relevant": _share([r["context_relevant"] for r in records]),
        "mixes_versions": _share([r["judge"]["mixes_versions"] for r in versioned]),
        "expect_found": _share([r.get("expect_found") for r in records]),  # refusals count as not found
        "quoted": _share([bool(r["quotes"]) for r in answered if "quotes" in r]),  # runs of a prompt without quotes: None
        "quotes_found": _share([q["found"] for q in quotes]),
        "second_ran": sum(1 for r in records if r.get("second")),
        "second_answered": sum(1 for r in records if (r.get("second") or {}).get("answered")),
        **agent_counts(records),
        "n_versioned": len(versioned),
        "judge_errors": sum(1 for r in answered if r.get("judge") and "error" in r["judge"]),
    }


def no_answer_scores(records):
    graded = [r for r in records if judged(r)]
    return {
        "n": len(records),
        "refused": _share([r["refusal"] for r in records]),
        "gated": _share([r["gated"] for r in records]),
        # declined in words but without the marker: the judge sees it, the code does not
        "declined_unmarked": _share([r["judge"]["declines"] for r in graded if not r["refusal"]]) if graded else None,
        "faithful": _share([r["judge"]["faithful"] for r in graded]),
        "second_ran": sum(1 for r in records if r.get("second")),
        "second_answered": sum(1 for r in records if (r.get("second") or {}).get("answered")),
        **agent_counts(records),
    }


def usage(calls, prices):
    """Tokens and list-price cost of all the run's calls, as if none came from the cache; how many did."""
    calls = [c for c in calls if c]
    tokens = {f: sum(c["usage"].get(f, 0) for c in calls) for f in TOKEN_FIELDS}
    cost = None
    if prices:
        cost = round((tokens["input_tokens"] * prices["input"] + tokens["output_tokens"] * prices["output"]
                      + tokens["cache_creation_input_tokens"] * prices.get("cache_write", prices["input"])
                      + tokens["cache_read_input_tokens"] * prices.get("cache_read", prices["input"])) / 1e6, 4)
    ms = [c["ms"] for c in calls if c.get("ms")]  # a cached call keeps the time it took when it was made
    cached = sum(1 for c in calls if c.get("cached"))
    return {"calls": len(calls) - cached, "cached": cached, **tokens, "cost_usd": cost,
            "p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95)}


def timing(records, gen_prices=None):
    """Per answer: the time after retrieval and with it (p50, p95), the generator's list price; what the second
    chance added (how often it ran, its time and its price) and how often the agent answered and searched."""
    timed = [r for r in records if r.get("gen")]
    after = [answer_ms(r) for r in timed]
    total = [r["retrieve_ms"] + answer_ms(r) for r in timed]
    seconds = [r for r in timed if r.get("second")]
    cost = usage([c for r in timed for c in calls(r)], gen_prices)["cost_usd"]
    extra = usage([r["second"]["gen"] for r in seconds], gen_prices)["cost_usd"]
    return {"n": len(timed), "p50_ms": percentile(after, 50), "p95_ms": percentile(after, 95),
            "p50_total_ms": percentile(total, 50), "p95_total_ms": percentile(total, 95),
            "cost_per_answer": round(cost / len(timed), 5) if cost is not None and timed else None,
            "second_ran": len(seconds), "second_share": _share([bool(r.get("second")) for r in timed]),
            "second_ms": percentile([r["second"]["retrieve_ms"] + r["second"]["gen"]["ms"] for r in seconds], 50),
            "second_cost_usd": extra if seconds else 0.0,
            "agent_share": _share([bool(r.get("agent")) for r in timed]),
            "searched_share": _share([bool(searches(r)) for r in timed])}


def summarize_answers(records, gen_prices=None, judge_prices=None):
    """{"answerable": {...}, "by_category": {...}, "no_answer": {...}, "generator": usage, "judge": usage,
    "timing": per answer}."""
    answerable = [r for r in records if r["category"] != "no_answer"]
    by_category = {}
    for r in answerable:
        by_category.setdefault(r["category"], []).append(r)
    gen_calls = [c for r in records for c in calls(r)]
    judge_calls = [c for r in records if r.get("judge") for c in r["judge"].get("calls", [])]
    return {"answerable": answerable_scores(answerable),
            "by_category": {c: answerable_scores(rs) for c, rs in by_category.items()},
            "no_answer": no_answer_scores([r for r in records if r["category"] == "no_answer"]),
            "generator": usage(gen_calls, gen_prices), "judge": usage(judge_calls, judge_prices),
            "timing": timing(records, gen_prices)}
