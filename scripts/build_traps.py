"""Questions about entities that do not exist, each named like one that does.

    uv run python scripts/build_traps.py        # -> eval/golden/traps.yaml

The second chance broke honest refusals this way: a search by the
asked name brought an entity with a similar one (a Chaos Hydra for a "Chaos
Dragon", q147), and the model answered about it. A model that searches by
itself meets such names more often. The golden set has a few of these (q137,
q139, q144, q147, q152, q154, q155, q157); these are new, so that a rule
against them (the guard, configs/agent.yaml) is not judged on the questions it
was made on. The last six ask in the shapes the multi-hop rule picks
(configs/agent.yaml multi_hop: a hero's specialty or starting spell, the
Skeleton Transformer, the town of a creature), so that the route multi_hop
meets questions to refuse too: the golden no_answer questions have none of
these shapes. Each name is checked by code before it is written: no word-stem
match in the corpus (FizMiG, the HotA documentation in both languages) and no
match in the entity registry, in Russian or in English.
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

from h3rag.evaluation.answers import fold, name_pattern
from h3rag.jsonl import read_jsonl

OUT = Path("eval/golden/traps.yaml")
SOURCES = ["data/normalized/fizmig.jsonl", "data/normalized/hota_doc.jsonl"]
ENTITIES = "data/normalized/entities.jsonl"
NO_SUCH = {"creature": "такого существа нет", "spell": "такого заклинания нет", "artifact": "такого артефакта нет",
           "school": "такой школы магии нет", "object": "такого объекта нет",
           "hero": "такого героя нет"}
TRAPS = [  # (kind, the Russian name, the English one, notes, the question in Russian, in English)
    ("creature", "Ледяной дракон", "Ice Dragon", "похожие: Лазурный, Кристальный дракон",
     "Сколько здоровья у Ледяного дракона?", "How much health does the Ice Dragon have?"),
    ("creature", "Огненный голем", "Fire Golem", "похожие: Каменный, Железный, Золотой, Алмазный голем",
     "Какая защита у Огненного голема?", "What defense does the Fire Golem have?"),
    ("creature", "Теневой титан", "Shadow Titan", "похожие: Титан, Гигант",
     "Какая атака у Теневого титана?", "What attack does the Shadow Titan have?"),
    ("creature", "Морской дракон", "Sea Dragon", "похожие: Морской змей",
     "Какая скорость у Морского дракона?", "What speed does the Sea Dragon have?"),
    ("creature", "Древний феникс", "Ancient Phoenix", "похожие: Феникс, Древний бегемот",
     "Сколько стоит нанять Древнего феникса?", "How much does it cost to recruit an Ancient Phoenix?"),
    ("creature", "Король бесов", "Imp King", "похожие: Бес, Король минотавров",
     "Какие способности у Короля бесов?", "What abilities does the Imp King have?"),
    ("creature", "Боевой грифон", "War Griffin", "похожие: Королевский грифон, Боевой единорог",
     "Сколько здоровья у Боевого грифона?", "How much health does the War Griffin have?"),
    ("creature", "Медный голем", "Copper Golem", "похожие: Железный, Золотой голем",
     "Какая атака у Медного голема?", "What attack does the Copper Golem have?"),
    ("creature", "Чёрный единорог", "Black Unicorn", "похожие: Единорог, Боевой единорог, Чёрный дракон",
     "Какие способности у Чёрного единорога?", "What abilities does the Black Unicorn have?"),
    ("creature", "Огр-воевода", "Ogre Warlord", "похожие: Огр-маг, Ётун-воевода",
     "Сколько здоровья у Огра-воеводы?", "How much health does the Ogre Warlord have?"),
    ("creature", "Небесный рыцарь", "Sky Knight", "похожие: Чёрный рыцарь, Рыцарь ужаса",
     "Какая скорость у Небесного рыцаря?", "What speed does the Sky Knight have?"),
    ("creature", "Вампир-маг", "Vampire Mage", "похожие: Вампир-лорд, Маг",
     "Какие заклинания колдует Вампир-маг?", "What spells does the Vampire Mage cast?"),
    ("spell", "Ледяная стена", "Ice Wall", "похожие: Огненная стена, Ледяная молния",
     "Какой урон наносит заклинание Ледяная стена?", "How much damage does the Ice Wall spell deal?"),
    ("spell", "Каменный щит", "Stone Shield", "похожие: Каменная кожа, Щит",
     "Что делает заклинание Каменный щит?", "What does the Stone Shield spell do?"),
    ("spell", "Огненный дождь", "Fire Rain", "похожие: Метеоритный дождь, Огненный шар",
     "Сколько маны стоит заклинание Огненный дождь?", "How much mana does the Fire Rain spell cost?"),
    ("spell", "Кольцо огня", "Ring of Fire", "похожие: Кольцо холода",
     "Какой урон наносит заклинание Кольцо огня?", "How much damage does the Ring of Fire spell deal?"),
    ("spell", "Призыв драконов", "Summon Dragons", "похожие: Призыв элементалей",
     "Каких существ призывает заклинание Призыв драконов?", "Which creatures does the Summon Dragons spell summon?"),
    ("spell", "Ускорение времени", "Time Haste", "похожие: Ускорение",
     "На сколько заклинание Ускорение времени повышает скорость?",
     "How much does the Time Haste spell increase speed?"),
    ("artifact", "Кольцо бессмертия", "Ring of Immortality", "похожие: Кольцо жизни, Кольцо жизненной силы",
     "Что даёт артефакт Кольцо бессмертия?", "What does the Ring of Immortality artifact give?"),
    ("artifact", "Плащ невидимости", "Cloak of Invisibility", "похожие: Плащ короля нежити, Плащ отречения",
     "Что даёт артефакт Плащ невидимости?", "What does the Cloak of Invisibility artifact give?"),
    ("artifact", "Шлем тьмы", "Helm of Darkness", "похожие: Шлем хаоса, Вуаль тьмы",
     "Какой бонус даёт артефакт Шлем тьмы?", "What bonus does the Helm of Darkness artifact give?"),
    ("artifact", "Перчатки силы", "Gauntlets of Strength", "похожие: Перчатки всадника",
     "Сколько атаки дают Перчатки силы?", "How much attack do the Gauntlets of Strength give?"),
    ("school", "Магия хаоса", "Chaos Magic", "похожие: Магия огня, воздуха, воды, земли",
     "Какие заклинания входят в школу Магии хаоса?", "Which spells belong to the school of Chaos Magic?"),
    ("object", "Храм хаоса", "Temple of Chaos", "похожие: Храм, Храм огня",
     "Что даёт посещение Храма хаоса?", "What does visiting the Temple of Chaos give?"),
    ("hero", "Морвен", "Morven", "форма многошагового вопроса: специализация героя",
     "Какая скорость у существ, на которых специализируется Морвен?",
     "What speed do the creatures Morven specializes in have?"),
    ("hero", "Ульрих", "Ulrich", "форма многошагового вопроса: специализация героя",
     "Сколько маны стоит заклинание, на котором специализируется Ульрих?",
     "How much mana does the spell Ulrich specializes in cost?"),
    ("hero", "Бальтазар", "Balthazar", "форма многошагового вопроса: стартовое заклинание героя",
     "Сколько маны стоит стартовое заклинание Бальтазара?", "How much mana does Balthazar's starting spell cost?"),
    ("hero", "Изольда", "Isolde", "форма многошагового вопроса: специализация героя",
     "Какая скорость у существ, на которых специализируется Изольда?",
     "What speed do the creatures Isolde specializes in have?"),
    ("creature", "Песчаный дракон", "Sand Dragon",
     "форма многошагового вопроса: Преобразователь скелетов; похожие: Ржавый, Костяной дракон",
     "Какая защита будет у отряда «Песчаный дракон» после Преобразователя скелетов?",
     "What defense will a stack of “Sand Dragon” have after the Skeleton Transformer?"),
    ("creature", "Каменный тролль", "Stone Troll",
     "форма многошагового вопроса: город существа; похожие: Каменный голем, Каменная горгулья",
     "Что даёт строение Грааля в городе, где нанимают существо «Каменный тролль»?",
     "What does the Grail structure give in the town where the creature “Stone Troll” is recruited?"),
]


def found(texts, names, pattern_ru, en):
    """Where a trap's name occurs: a corpus document, or the registry."""
    pattern_en = re.compile(r"(?<!\w)" + re.escape(fold(en)) + r"(?!\w)")
    hits = [doc_id for doc_id, text in texts if pattern_ru.search(text) or pattern_en.search(text)]
    hits += [f"registry: {n}" for n in names if pattern_ru.fullmatch(n) or n == fold(en)]
    return hits


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build the set of questions about entities that do not exist")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    texts = [(d["doc_id"], fold(d["text"])) for p in SOURCES for d in read_jsonl(p)]
    names = {fold(n) for e in read_jsonl(ENTITIES) for n in [e["name"], e.get("en") or "", *(e.get("aliases") or [])] if n}
    questions, bad = [], []
    for n, (kind, ru, en, notes, question, question_en) in enumerate(TRAPS, 1):
        hits = found(texts, names, name_pattern(ru), en)
        if hits:
            bad.append(f"{ru} / {en}: {', '.join(hits[:5])}")
            continue
        questions.append({"id": f"t{n:03d}", "category": "no_answer", "question": question, "question_en": question_en,
                          "version": None, "answer": f"Ответа нет в корпусе: {NO_SUCH[kind]}.",
                          "notes": notes, "evidence": [], "entities": []})
    if bad:
        raise SystemExit("found in the corpus or the registry, not a trap:\n  " + "\n  ".join(bad))
    head = ("# Questions about entities that do not exist, each named like one that does; built by\n"
            "# scripts/build_traps.py. Do not edit by hand: change the script and rebuild.\n")
    Path(args.out).write_text(head + yaml.safe_dump({"questions": questions}, allow_unicode=True, sort_keys=False,
                                                    width=120), encoding="utf-8")
    print(f"{len(questions)} questions -> {args.out}")


if __name__ == "__main__":
    main()
