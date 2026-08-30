"""The golden questions with their variants, the way players type them.

The variants live beside the golden set, by question id (configs/eval.yaml:
`variants`), so the golden file and its hash stay as they were:
    player  the question as a player types it: slang, short, no punctuation (reviewed by a player)
    typo    the canonical question with one typo, made by code
A variant becomes the question field `question_player` / `question_typo`, which
configs/eval.yaml maps to the query languages `player` and `typo`. A question
without a variant is simply not asked in that language. A field may hold several
formulations (a list): each is asked, the further ones under ids "q003~2",
"q003~3". Evidence, labels and split are always the question's own.

Another question set of configs/eval.yaml (`synthetic`, multi-hop
questions built by code; `hops`, two-hop questions whose second link
the question does not name, and `traps`, questions about entities that do not
exist) is evaluated the same way in place of the golden file.
"""
from pathlib import Path

from h3rag.config import load_config
from h3rag.hashing import text_sha256

VARIANT_FIELDS = {"player": "question_player", "typo": "question_typo"}
SETS = ("golden", "synthetic", "hops", "traps")


def question_set(cfg, name):
    """The eval config with the question set `name` in place of the golden file (a set has no variants)."""
    return cfg if name == "golden" else {**cfg, "golden": cfg[name], "variants": None}


def load_questions(cfg):
    """The golden questions of cfg["golden"], with the variants of cfg["variants"] merged in when that file exists."""
    questions = load_config(cfg["golden"])["questions"]
    path = cfg.get("variants")
    if path and Path(path).is_file():
        by_id = {v["id"]: v for v in load_config(path)["questions"]}
        unknown = set(by_id) - {q["id"] for q in questions}
        if unknown:
            raise SystemExit(f"{path}: ids not in the golden set: {', '.join(sorted(unknown))}")
        for q in questions:
            for key, field in VARIANT_FIELDS.items():
                if by_id.get(q["id"], {}).get(key):
                    q[field] = by_id[q["id"]][key]
    return questions


def query_variants(q, field):
    """[(qid, text)] of a question in the language of `field`: one text, or each of a list of formulations."""
    texts = q[field] if isinstance(q[field], list) else [q[field]]
    return [(q["id"] if n == 1 else f"{q['id']}~{n}", text) for n, text in enumerate(texts, 1)]


def base_id(qid):
    """The golden question a query id belongs to: "q003~2" -> "q003"."""
    return qid.split("~")[0]


def variants_record(cfg):
    """What a run records about the variants file (None when there is none)."""
    path = cfg.get("variants")
    return {"file": path, "sha256": text_sha256(path)} if path and Path(path).is_file() else None
