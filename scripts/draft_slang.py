"""Draft the slang dictionary — what players call entities and game terms.

    uv run python scripts/draft_slang.py      # writes data/slang/slang_draft.json

1. Entities: for every creature, hero, spell, artifact, skill and town of the
   registry, the model names the slang and abbreviations Russian-speaking
   players widely use, or none, with its confidence.
2. Terms: slang for the words of the game the corpus writes out ("хп" for
   здоровье, "деф" for защита).
A draft only: a player reviews it, and only what the review keeps goes to
configs/slang.yaml. The calls are cached in data/slang/llm_cache.
"""
import json
import re
import sys
from pathlib import Path

from h3rag.config import load_config
from h3rag.generate.llm import LLM
from h3rag.jsonl import read_jsonl
from h3rag.pipeline import MODELS_CONFIG

ENTITIES = "data/normalized/entities.jsonl"
TYPES = ["creature", "hero", "spell", "artifact", "skill", "town"]
OUT = Path("data/slang/slang_draft.json")
CACHE = "data/slang/llm_cache"
BATCH = 60

ENTITY_SYSTEM = """Ты опытный русскоязычный игрок в Heroes of Might and Magic III (SoD и HotA) и знаешь,
как игроки на форумах, в чатах, на стримах и в Discord называют существ, героев, заклинания,
артефакты, навыки и города. Тебе дают список сущностей с официальными русскими и английскими
названиями. Для каждой перечисли сленговые названия и сокращения, которые действительно широко
используют русскоязычные игроки: «арх» для Архангела, «чд» для Чёрного дракона, «дд» для Двери
измерений, «тп» для Городского портала, «некра» для Некромантии. Не перечисляй официальные названия,
их падежи и опечатки. Если не уверен, что сленг распространён, — не пиши его. У большинства
сущностей сленга нет: это нормально.
Ответ — только JSON-массив, только по сущностям, у которых сленг есть:
[{"id": "creature:archangel", "slang": [{"alias": "арх", "confidence": "high"}]}]
confidence: "high" — знает почти каждый игрок; "medium" — встречается, но не везде."""

TERMS_SYSTEM = """Ты опытный русскоязычный игрок в Heroes of Might and Magic III. Справочник пишет игровые
понятия литературно: здоровье, атака, защита, урон, скорость, прирост, заклинание, существо, отряд,
навык, вторичный навык, первичные навыки, специализация, опыт, очки заклинаний (мана), запас хода,
сопротивление магии, удача, боевой дух, ответный удар, стрелок, улучшение существа, жилище, город,
герой, артефакт, сборный артефакт, карта приключений, поле боя, осада.
Перечисли сленг и сокращения, которыми русскоязычные игроки широко называют эти понятия в чатах
и на форумах («хп» — здоровье, «деф» — защита). Не придумывай. Для каждого укажи понятие из списка выше.
Ответ — только JSON-массив: [{"slang": "хп", "means": "здоровье", "confidence": "high"}]"""


def ask(llm, system, user, check):
    for attempt in range(2):
        res = llm.complete(system, user, attempt=attempt)
        match = re.search(r"\[.*\]", res["text"], re.S)
        try:
            items = json.loads(match.group(0)) if match else None
            if isinstance(items, list) and all(check(i) for i in items):
                return items, res
        except json.JSONDecodeError:
            pass
        print("not a valid reply, asking again")
    raise SystemExit("no valid reply")


def cost(res):
    if res["cached"]:
        return 0.0
    u = res["usage"]
    return (u["input_tokens"] * 2.0 + u["cache_creation_input_tokens"] * 2.5 + u["output_tokens"] * 10.0) / 1e6


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    entities = [e for e in read_jsonl(ENTITIES) if e["type"] in TYPES]
    gen = load_config(MODELS_CONFIG)["generator"]
    llm = LLM.from_config({**gen, "max_tokens": 4096}, CACHE)
    known, spent, proposals = {e["id"] for e in entities}, 0.0, []
    for start in range(0, len(entities), BATCH):
        batch = [{"id": e["id"], "name": e["name"], "en": e.get("en")} for e in entities[start:start + BATCH]]
        items, res = ask(llm, ENTITY_SYSTEM, "Сущности:\n" + json.dumps(batch, ensure_ascii=False, indent=1),
                         lambda i: i.get("id") in known and isinstance(i.get("slang"), list))
        spent += cost(res)
        proposals += [{"id": i["id"], "alias": s["alias"].strip(), "confidence": s.get("confidence", "medium")}
                      for i in items for s in i["slang"] if s.get("alias", "").strip()]
        print(f"entities {start}–{start + len(batch)}: {len(items)} with slang")
    terms, res = ask(llm, TERMS_SYSTEM, "Перечисли сленг.", lambda i: i.get("slang") and i.get("means"))
    spent += cost(res)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    names = {e["id"]: e for e in entities}
    OUT.write_text(json.dumps({
        "entities": [{**p, "type": names[p["id"]]["type"], "name": names[p["id"]]["name"]} for p in proposals],
        "terms": [{"slang": t["slang"].strip(), "means": t["means"].strip(), "confidence": t.get("confidence", "medium")}
                  for t in terms],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(proposals)} entity aliases, {len(terms)} terms -> {OUT}; about ${spent:.2f} at list price")


if __name__ == "__main__":
    main()
