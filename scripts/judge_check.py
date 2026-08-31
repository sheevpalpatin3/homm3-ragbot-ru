"""Does the judge catch errors? Planted errors in answers it passed, with the verdict known by construction.

    uv run python scripts/judge_check.py RUN [--n 12] [--seed 0]

From an answer run, take answers the judge called faithful and correct, and
make from each:
- number:   one number of the answer changed (250 -> 251): should be unfaithful and not correct;
- invented: a made-up sentence with a citation appended: should be unfaithful;
- version:  for a question about a version, the other version's rule given as the asked one's:
            should mix versions and not be correct;
- repeat:   the same answer judged again (past the cache): should get the same verdict.
The judge sees the same sources as for the original. The verdicts are saved to
data/eval/judge_check.json; the detection rates are printed.
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict

from h3rag.config import load_config
from h3rag.evaluation.judge import judge_message, parse_verdict
from h3rag.evaluation.runs import load_run, resolve
from h3rag.generate.answer import context_text
from h3rag.generate.llm import LLM
from h3rag.jsonl import read_jsonl

INVENTED = {"ru": "Кроме того, этот эффект срабатывает только по воскресеньям и удваивается в полнолуние [1].",
            "en": "Besides, this effect works only on Sundays and doubles at full moon [1]."}
NUMBER = re.compile(r"\d+")
CITATIONS = re.compile(r"\[[\d,;\s–-]+\]")


def change_number(text, rng):
    """The answer with one number changed (not one inside a citation), or None when it has none."""
    cited = [m.span() for m in CITATIONS.finditer(text)]
    found = [m for m in NUMBER.finditer(text) if not any(s <= m.start() < e for s, e in cited)]
    if not found:
        return None
    m = rng.choice(found)
    value = int(m.group(0))
    return text[:m.start()] + str(value + 1 if value < 10 else value + 10) + text[m.end():]


def main():
    parser = argparse.ArgumentParser(description="Plant errors in judged answers and see whether the judge catches them")
    parser.add_argument("run")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config("configs/eval.yaml")
    models, prompts = load_config("configs/models.yaml"), load_config("configs/prompts.yaml")
    run = load_run(resolve(args.run, cfg["answers_dir"], cfg["answers_last"]))
    questions = {q["id"]: q for q in load_config(cfg["golden"])["questions"]}
    chunks = {c["chunk_id"]: c for c in read_jsonl(run["setup"]["chunking"]["file"])}
    j = models["judge"]
    llm = LLM.from_config(j, cfg["llm_cache"])

    passed = [r for r in run["results"] if not r["refusal"] and r.get("judge") and "error" not in r["judge"]
              and r["judge"]["faithful"] and r["judge"]["correct"] == "correct"]
    rng = random.Random(args.seed)
    by_category = defaultdict(list)
    for r in passed:
        by_category[r["category"]].append(r)
    picked = []  # round-robin over categories, so the sample is not all of one kind
    pools = [rng.sample(rs, len(rs)) for rs in by_category.values()]
    while len(picked) < args.n and any(pools):
        for pool in pools:
            if pool and len(picked) < args.n:
                picked.append(pool.pop())

    cases = []
    for r in picked:
        q = questions[r["qid"]]
        context = context_text([(0.0, chunks[c]) for c in r["hits"]])
        version = r["version"]
        planted = {"repeat": r["answer"], "invented": r["answer"].rstrip() + " " + INVENTED[r["lang"]]}
        changed = change_number(r["answer"], rng)
        if changed:
            planted["number"] = changed
        if version and q.get("other_version_answer"):
            planted["version"] = f"В {version}: {q['other_version_answer']} [1]." if r["lang"] == "ru" \
                else f"In {version}: {q['other_version_answer']} [1]."
        for kind, answer in planted.items():
            attempt = 2 if kind == "repeat" else 0  # the repeat goes past the cached verdict
            user = judge_message(r["query"], context, answer, q["answer"], version, q.get("other_version_answer"))
            res = llm.complete(prompts["judge_prompt"], user, attempt)
            try:
                verdict = parse_verdict(res["text"])
            except ValueError as e:
                verdict = {"error": str(e)}
            cases.append({"qid": r["qid"], "lang": r["lang"], "category": r["category"], "kind": kind,
                          "answer": answer, "verdict": verdict, "cached": res["cached"]})

    def caught(case):
        v = case["verdict"]
        if "error" in v:
            return None
        if case["kind"] == "number":
            return not v["faithful"] or v["correct"] != "correct"
        if case["kind"] == "invented":
            return not v["faithful"]
        if case["kind"] == "version":
            return bool(v["mixes_versions"]) or v["correct"] != "correct"
        return v["faithful"] and v["correct"] == "correct"  # repeat: the original verdict holds

    rows = defaultdict(list)
    for case in cases:
        case["caught"] = caught(case)
        rows[case["kind"]].append(case["caught"])
    with open("data/eval/judge_check.json", "w", encoding="utf-8") as f:
        json.dump({"run": args.run, "n": len(picked), "cases": cases}, f, ensure_ascii=False, indent=1)
    print(f"{len(picked)} judged answers from {args.run}; planted errors:")
    for kind in ("number", "invented", "version", "repeat"):
        got = [x for x in rows[kind] if x is not None]
        if got:
            print(f"  {kind:9} {sum(got)}/{len(got)} {'caught' if kind != 'repeat' else 'same verdict'}")
    for case in cases:
        if case["caught"] is False:
            print(f"  MISSED {case['qid']} {case['kind']}: {case['verdict']}")


if __name__ == "__main__":
    main()
