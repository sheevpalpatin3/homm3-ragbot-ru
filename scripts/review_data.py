"""The drafts for a player's review, with the warnings code can give.

    uv run python scripts/review_data.py      # writes data/slang/review.json

Warnings: a one-word alias that is a common word of the corpus (it would fire on
ordinary questions), an alias proposed for several entities, an alias that is
another entity's name. An alias that is only a form of the official name
("гидры" for Гидра) is marked `form`: the matcher already finds it.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from h3rag.chunk.run import CONFIG_PATH as CHUNKING_CONFIG
from h3rag.config import load_config
from h3rag.jsonl import read_jsonl
from h3rag.retrieve.entities import _norm_text, common_terms
from h3rag.retrieve.lexical import MorphAnalyzer

DRAFT = Path("data/slang/slang_draft.json")
PLAYER = Path("eval/golden/player_draft.yaml")
OUT = Path("data/slang/review.json")
RETRIEVAL_CONFIG = "configs/retrieval.yaml"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(RETRIEVAL_CONFIG)
    texts = [d["text"] for p in load_config(CHUNKING_CONFIG)["inputs"] for d in read_jsonl(p)]
    common = common_terms(texts, cfg["entity_common_share"])
    analyzer = MorphAnalyzer()
    entities = list(read_jsonl(cfg["entities_file"]))
    names = defaultdict(set)
    for e in entities:
        for name in [e["name"], e.get("en")] + list(e.get("aliases") or []):
            if name:
                names[_norm_text(name)].add(e["name"])
    draft = json.loads(DRAFT.read_text(encoding="utf-8"))
    owners = defaultdict(set)
    for p in draft["entities"]:
        owners[_norm_text(p["alias"])].add(p["name"])

    official = {e["name"]: analyzer.terms(e["name"]) for e in entities}

    def form(alias, own):
        return own is not None and analyzer.terms(alias) == official.get(own)

    def warnings(alias, own=None):
        out = []
        terms = analyzer.terms(alias)
        if len(terms) == 1 and terms[0] in common:
            out.append("обычное слово корпуса")
        others = names.get(_norm_text(alias), set()) - {own}
        if others:
            out.append("уже название: " + ", ".join(sorted(others)))
        if own and len(owners[_norm_text(alias)]) > 1:
            out.append("предложено для: " + ", ".join(sorted(owners[_norm_text(alias)])))
        return out

    player = yaml.safe_load(PLAYER.read_text(encoding="utf-8"))["questions"]
    review = {
        "questions": [{"id": q["id"], "category": q["category"], "question": q["question"], "player": q["player"],
                       "slang": q["slang"], "typo": q["typo"], "typo_kind": q["typo_kind"]} for q in player],
        "entities": [{**p, "form": form(p["alias"], p["name"]), "warnings": warnings(p["alias"], p["name"])}
                     for p in draft["entities"]],
        "terms": [{**t, "warnings": warnings(t["slang"])} for t in draft["terms"]],
    }
    OUT.write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
    flagged = sum(1 for p in review["entities"] if p["warnings"]) + sum(1 for t in review["terms"] if t["warnings"])
    print("forms of the official name:", ", ".join(p["alias"] for p in review["entities"] if p["form"]))
    print(f"{len(review['questions'])} questions, {len(review['entities'])} aliases, {len(review['terms'])} terms; "
          f"{flagged} with warnings -> {OUT}")
    for p in review["entities"] + review["terms"]:
        if p["warnings"]:
            print(" ", p.get("alias") or p.get("slang"), "→", p.get("name") or p.get("means"), "|", "; ".join(p["warnings"]))


if __name__ == "__main__":
    main()
