"""Turn a player's review into the slang dictionary and the player set.

    uv run python scripts/apply_review.py data/slang/review_export     # the review page's decisions
    uv run python scripts/apply_review.py --draft                        # every proposal, for development only

Inputs: data/slang/review.json (what the review page showed) and the page's
database, exported (`decisions/<key>.json`, `additions/<id>.json`).
Outputs:
- configs/slang.yaml: the aliases and term slang kept by the review, the names
  the player wrote under a proposal ("ещё варианты", for the same entity or
  meaning, kept even when the proposal itself was dropped) and the player's own
  additions; an alias of several entities lists all their names;
- eval/golden/player.yaml: the player variants kept (as the player edited them;
  formulations separated by "/" become a list) and the typo variants of every
  drafted question (made by code, not reviewed).
An undecided question is left out. An undecided name or term is left out by
default; --undecided keep keeps it (the player's rule for this review: "where I
chose nothing — keep, players say it"). A dropped proposal keeps the names the
player wrote under it.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REVIEW = Path("data/slang/review.json")
NAMES = re.compile(r"\s*[/;,]\s*")  # what the player typed between names
QUESTIONS = re.compile(r"\s*/\s*")    # between formulations of a question (a comma is punctuation there)


def split(text, separators=NAMES):
    """The variants a player typed in one field, in order, without repeats."""
    out = []
    for part in separators.split(text or ""):
        part = part.strip()
        if part and part.lower() not in (o.lower() for o in out):
            out.append(part)
    return out
SLANG = Path("configs/slang.yaml")
PLAYER = Path("eval/golden/player.yaml")


def read_export(folder):
    """{collection: {doc id: body}} from an export of the review page's database."""
    out = defaultdict(dict)
    for path in Path(folder).rglob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        body = doc.get("data", doc) if isinstance(doc, dict) else doc
        out[path.parent.name][doc.get("id", path.stem) if isinstance(doc, dict) else path.stem] = body
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Write the slang dictionary and the player set from the review")
    parser.add_argument("export", nargs="?", help="the exported database of the review page")
    parser.add_argument("--draft", action="store_true", help="keep every proposal (development only)")
    parser.add_argument("--undecided", choices=["drop", "keep"], default="drop",
                        help="a name or term the player made no choice on (default: drop)")
    args = parser.parse_args()
    if not args.export and not args.draft:
        raise SystemExit("give the exported review, or --draft")
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    db = read_export(args.export) if args.export else {"decisions": {}, "additions": {}}
    decided = db["decisions"]

    def kept(key, default_keep):
        if args.draft:
            return default_keep
        decision = (decided.get(key) or {}).get("decision")
        return decision == "keep" or (decision is None and args.undecided == "keep")

    aliases = defaultdict(list)  # alias -> official names

    def alias(name, official):
        if official not in aliases[name]:
            aliases[name].append(official)

    for i, e in enumerate(review["entities"]):
        if not e.get("form") and kept(f"e-{i}", True):
            alias(e["alias"], e["name"])
        for more in split((decided.get(f"e-{i}") or {}).get("extra")):  # written under the proposal
            alias(more, e["name"])
    terms = [{"slang": t["slang"], "means": t["means"]} for i, t in enumerate(review["terms"]) if kept(f"t-{i}", True)]
    for i, t in enumerate(review["terms"]):
        terms += [{"slang": more, "means": t["means"]} for more in split((decided.get(f"t-{i}") or {}).get("extra"))]
    for a in db["additions"].values():
        if a.get("kind") == "entity" and a.get("alias") and a.get("name"):
            for more in split(a["alias"]):
                alias(more, a["name"])
        elif a.get("kind") == "term" and a.get("slang") and a.get("means"):
            terms += [{"slang": more, "means": a["means"]} for more in split(a["slang"])]
    seen, unique = set(), []
    for term in terms:
        if (term["slang"].lower(), term["means"]) not in seen:
            seen.add((term["slang"].lower(), term["means"]))
            unique.append(term)
    terms = unique
    slang = {"entities": [{"alias": alias, "names": names} for alias, names in sorted(aliases.items()) if names],
             "terms": terms}
    head = ("# DRAFT: every model proposal, not reviewed — development only\n" if args.draft else
            "# Player slang kept by a player's review (scripts/apply_review.py)\n")
    SLANG.write_text(head + yaml.safe_dump(slang, allow_unicode=True, sort_keys=False, width=110), encoding="utf-8")

    questions = []
    for q in review["questions"]:
        item = {"id": q["id"]}
        d = decided.get(f"q-{q['id']}")
        if args.draft or (d and d.get("decision") == "keep"):
            formulations = split((d or {}).get("text") or q["player"], QUESTIONS) if not args.draft else [q["player"]]
            item["player"] = formulations[0] if len(formulations) == 1 else formulations
        if q.get("typo"):
            item["typo"] = q["typo"]
        questions.append(item)
    head = ("# DRAFT: the model's player variants, not reviewed — development only\n" if args.draft else
            "# Golden questions as players type them (kept by a player's review) and with a typo (by code)\n"
            "# evidence, labels and splits are the golden question's own (eval/golden/questions.yaml)\n")
    PLAYER.write_text(head + yaml.safe_dump({"questions": questions}, allow_unicode=True, sort_keys=False, width=120),
                      encoding="utf-8")
    edited = sum(1 for q in review["questions"] if (decided.get(f"q-{q['id']}") or {}).get("text")
                 not in (None, q["player"]))
    formulations = sum(len(q["player"]) if isinstance(q.get("player"), list) else 1 for q in questions if "player" in q)
    print(f"{SLANG}: {len(slang['entities'])} aliases, {len(terms)} terms; "
          f"{PLAYER}: {sum(1 for q in questions if 'player' in q)} questions with player variants "
          f"({formulations} formulations, {edited} edited), {sum(1 for q in questions if 'typo' in q)} typos")


if __name__ == "__main__":
    main()
