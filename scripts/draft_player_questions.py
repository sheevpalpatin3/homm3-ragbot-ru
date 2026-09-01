"""Draft the player-style variants of golden questions.

    uv run python scripts/draft_player_questions.py      # writes eval/golden/player_draft.yaml

15 questions of each category entity, numeric, comparison and version (a seeded
sample) get two variants:
- player: the question as a player types it in a chat or a search box (slang
  names, short, lowercase, little punctuation). The model drafts it; a variant
  stays only after a player's review (eval/golden/player.yaml);
- typo: the canonical question with one typo, made by code (seeded), in the
  longest word of an entity's name: a lost double letter, a dropped or swapped
  letter, an unstressed vowel, a neighbouring key.
The model's calls are cached in data/slang/llm_cache: a re-run costs nothing.
"""
import json
import random
import re
import sys
from pathlib import Path

import yaml

from h3rag.config import load_config
from h3rag.generate.llm import LLM
from h3rag.jsonl import read_jsonl
from h3rag.pipeline import MODELS_CONFIG

GOLDEN = "eval/golden/questions.yaml"
ENTITIES = "data/normalized/entities.jsonl"
OUT = Path("eval/golden/player_draft.yaml")
CACHE = "data/slang/llm_cache"
CATEGORIES = ["entity", "numeric", "comparison", "version"]
PER_CATEGORY, SEED, BATCH = 15, 11, 20

SYSTEM = """Ты опытный русскоязычный игрок в Heroes of Might and Magic III (SoD и HotA). Тебе дают вопросы,
написанные аккуратным литературным языком. Перепиши каждый так, как его напечатал бы обычный игрок
в чате, в Discord или в поиске:
- коротко, в нижнем регистре, часто без знаков препинания и без вежливых слов;
- названия существ, героев, заклинаний, артефактов, навыков и городов — так, как их называют игроки:
  принятый сленг и сокращения («арх», «чд», «дд», «тп», «некра»), если такой сленг действительно
  широко распространён. Если общепринятого сленга для названия нет, оставь название, можно
  в разговорной форме;
- характеристики — как говорят игроки («хп» вместо «здоровья», «деф» вместо «защиты»), если это
  естественно;
- версию, если она названа, — как игроки: «в хоте», «в соде», «в оригинале»;
- смысл вопроса не меняй, ничего не добавляй и не убирай; опечаток не делай; не придумывай сленг,
  которого нет.
Ответ — только JSON-массив, по объекту на вопрос, в том же порядке:
[{"id": "q001", "player": "вопрос как пишет игрок", "slang": [{"used": "арх", "means": "Архангел"}]}]
В "slang" перечисли каждое сленговое слово или сокращение, которое ты использовал, и что оно значит;
если сленга нет — пустой список."""


def sample(questions):
    rng = random.Random(SEED)
    picked = []
    for category in CATEGORIES:
        pool = sorted((q for q in questions if q["category"] == category), key=lambda q: q["id"])
        picked += sorted(rng.sample(pool, min(PER_CATEGORY, len(pool))), key=lambda q: q["id"])
    return picked


def typo_word(question, names):
    """The word to misspell: the longest word (5+ letters) of a labeled entity's name, else the longest word."""
    words = re.findall(r"[^\W\d_]{5,}", question)
    stems = {w.lower()[:4] for name in names for w in re.findall(r"[^\W\d_]{5,}", name)}
    named = [w for w in words if w.lower()[:4] in stems]
    return max(named or words, key=len) if (named or words) else None


# neighbours on the ЙЦУКЕН keyboard, for a slipped finger
ROWS = ["йцукенгшщзхъ", "фывапролджэ", "ячсмитьбю"]
NEIGHBOURS = {ch: row[max(0, i - 1):i] + row[i + 1:i + 2] for row in ROWS for i, ch in enumerate(row)}
VOWELS = {"о": "а", "а": "о", "е": "и", "и": "е", "я": "е"}  # unstressed vowels sound alike


def misspell(word, rng):
    """One realistic typo inside the word (the first letter stays): a lost double letter, a dropped or a swapped
    letter, an unstressed vowel, a neighbouring key."""
    inner = list(range(1, len(word) - 1))
    doubled = [i for i in range(1, len(word)) if word[i].lower() == word[i - 1].lower()]
    if doubled:  # the commonest one: "Армагедон", "Балиста"
        i = rng.choice(doubled)
        return word[:i] + word[i + 1:], "undouble"
    options = [("drop", i) for i in inner] + [("swap", i) for i in inner[:-1]]
    options += [("vowel", i) for i in inner if word[i].lower() in VOWELS]
    options += [("key", i) for i in inner if NEIGHBOURS.get(word[i].lower())]
    kind, i = rng.choice(options)
    if kind == "drop":
        return word[:i] + word[i + 1:], kind
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:], kind
    if kind == "vowel":
        return word[:i] + VOWELS[word[i].lower()] + word[i + 1:], kind
    return word[:i] + rng.choice(NEIGHBOURS[word[i].lower()]) + word[i + 1:], kind


def parse(text, ids):
    match = re.search(r"\[.*\]", text, re.S)
    items = json.loads(match.group(0)) if match else None
    if not isinstance(items, list) or [i.get("id") for i in items] != ids:
        raise ValueError("the reply is not the list of the asked ids")
    return {i["id"]: i for i in items}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    questions = load_config(GOLDEN)["questions"]
    names = {e["id"]: e for e in read_jsonl(ENTITIES)}
    picked = sample(questions)
    rng = random.Random(SEED)
    gen = load_config(MODELS_CONFIG)["generator"]
    llm = LLM.from_config({**gen, "max_tokens": 4096}, CACHE)
    drafts, spent = {}, 0.0
    for start in range(0, len(picked), BATCH):
        batch = picked[start:start + BATCH]
        lines = [{"id": q["id"], "question": q["question"],
                  "names": [names[e]["name"] for e in q.get("entities") or [] if e in names]} for q in batch]
        user = "Вопросы:\n" + json.dumps(lines, ensure_ascii=False, indent=1)
        for attempt in range(2):
            res = llm.complete(SYSTEM, user, attempt=attempt)
            try:
                drafts.update(parse(res["text"], [q["id"] for q in batch]))
                break
            except (ValueError, json.JSONDecodeError) as e:
                print(f"batch {start}: {e}, asking again")
        else:
            raise SystemExit(f"batch {start}: no valid reply")
        u = res["usage"]
        spent += (u["input_tokens"] * 2.0 + u["cache_creation_input_tokens"] * 2.5 + u["output_tokens"] * 10.0) / 1e6 \
            if not res["cached"] else 0.0
    items = []
    for q in picked:
        entity_names = [names[e]["name"] for e in q.get("entities") or [] if e in names]
        word = typo_word(q["question"], entity_names)
        typo, kind = misspell(word, rng) if word else (None, None)
        draft = drafts[q["id"]]
        items.append({"id": q["id"], "category": q["category"], "question": q["question"],
                      "player": draft["player"].strip(),
                      "slang": [f"{s['used']} = {s['means']}" for s in draft.get("slang") or []],
                      "typo": q["question"].replace(word, typo, 1) if word else None,
                      "typo_kind": f"{word} -> {typo} ({kind})" if word else None})
    OUT.write_text("# Drafts: player variants by the model, typos by code — to be reviewed "
                   "\n" + yaml.safe_dump({"questions": items}, allow_unicode=True, sort_keys=False,
                                                           width=110), encoding="utf-8")
    print(f"{len(items)} questions -> {OUT}; model calls cost about ${spent:.3f} at list price")


if __name__ == "__main__":
    main()
