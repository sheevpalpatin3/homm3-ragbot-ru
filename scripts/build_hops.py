"""Two-hop questions whose second link the question does not name.

    uv run python scripts/build_hops.py        # -> eval/golden/hops.yaml

The golden multi-hop questions and the synthetic set mostly find
both links with one search: the hero's card holds its specialty's rows, the
rule has a chunk of its own. These questions name the first link, and the plain
search does not bring the second (checked on prototypes before the set was
built):
- town_grail   "Что даёт строение Грааля в городе, где нанимают существо «<существо>»?"
  hop 1: the creature's town (its row in the FizMiG 3.1 table of the town);
  hop 2: the town's Grail structure (the table of FizMiG 4.4, the HotA page of
  the structure). Checked by code: the structure's name is in the answer.
- transformer  "Какая <параметр> будет у отряда «<существо>» после Преобразователя скелетов?"
  hop 1: what the Skeleton Transformer makes of the creature (FizMiG 5.1 and
  6.1): dragons, hydras, sea serpents, couatls and their upgrades become Bone
  Dragons, the rest Skeletons; hop 2: that creature's attack, defense, health or
  speed (FizMiG 3.1, 7.2). Checked by code: the number, and for a Bone Dragon its name.
Bone and ghost dragons are left out (in SoD they become Skeletons), the crystal
dragon too (5.1 does not list it among the dragons), and the creatures of the
golden multi-hop questions (q122, q129: Аспид and its base, the sea serpent).
Two creatures of each town for town_grail and eleven Skeletons for transformer
are drawn with a fixed seed. Every fact carries quotes found in the corpus, in
the golden-set format.
"""
import argparse
import random
import sys
from pathlib import Path

import yaml

from build_synthetic import ENTITIES, SOURCES, Corpus, card_stats, cell, column, plain
from h3rag.jsonl import read_jsonl

OUT = Path("eval/golden/hops.yaml")
SEED = 15
GRAIL_DOC = "fizmig:4.4/КАК_ПОСТРОИТЬ_ХРАМ_ГРААЛЯ"
TOWNS = {  # the FizMiG 3.1 table of a town: (the town, its Grail structure's names, the structure's cell in 4.4, HotA page)
    "fizmig:3.1/Существа_Замка": ("Замок", ["Колосс"], "Колосс +2 к боевому духу всех дружественных героев", None),
    "fizmig:3.1/Существа_Оплота": ("Оплот", ["Хранитель духа"], "Хранитель духа +2 к удаче всех дружественных героев",
                                   None),
    "fizmig:3.1/Существа_Башни": ("Башня", ["Небесный корабль"], "Небесный корабль Открывает всю карту.", None),
    "fizmig:3.1/Существа_Инферно": ("Инферно", ["Огненное божество", "Бог огня"],
                                    "Огненное божество (Бог огня) Каждая неделя становится Неделей беса", None),
    "fizmig:3.1/Существа_Некрополиса": ("Некрополис", ["Темница душ"],
                                        "Темница душ +20% к навыку Некромантии всех героев игрока", None),
    "fizmig:3.1/Существа_Темницы": ("Темница", ["Хранитель земли"], "Хранитель земли +12 к силе магии героя при обороне",
                                    None),
    "fizmig:3.1/Существа_Цитадели": ("Цитадель", ["Памятник полководцам", "Памятник богам войны"],
                                     "Памятник полководцам (Памятник богам войны) +20 к атаке героя при обороне", None),
    "fizmig:3.1/Существа_Крепости": ("Крепость", ["Плотоядное растение"],
                                     "Плотоядное растение +10 к атаке и защите героя при обороне", None),
    "fizmig:3.1/Существа_Сопряжения": ("Сопряжение", ["Северное сияние", "Радуга"],
                                       "Северное сияние (Радуга) Позволяет героям изучить все игровые заклинания", None),
    "fizmig:3.1/Существа_Причала": ("Причал", ["Путеводная звезда"],
                                    "Путеводная звезда Любой тип земли становится родным для всех существ Причала",
                                    "hota_doc:ru:cove/structures/lodestar"),
    "fizmig:3.1/Существа_Фабрики": ("Фабрика", ["Громоотвод"], "Громоотвод В каждом бою игрока",
                                    "hota_doc:ru:factory/structures/lightning-rod"),
    "fizmig:3.1/Существа_Кронверка": ("Кронверк", ["Духи Праотцев"], "Духи Праотцев +20 к защите героя при обороне",
                                      "hota_doc:ru:bulwark/structures/spirits-of-the-forebears"),
}
BONE_DRAGON = ["creature:green-dragon", "creature:gold-dragon", "creature:red-dragon", "creature:black-dragon",
               "creature:faerie-dragon", "creature:rust-dragon", "creature:azure-dragon", "creature:hydra",
               "creature:chaos-hydra", "creature:couatl", "creature:crimson-couatl"]
LEFT_OUT = {"creature:bone-dragon", "creature:ghost-dragon", "creature:crystal-dragon", "creature:sea-serpent",
            "creature:haspid", "creature:dragon-fly"}
TO_BONE_DRAGON = [  # where the corpus says what becomes a Bone Dragon
    ("fizmig:6.1/НЕКРОПОЛИС", "Все драконы, Гидры, Морские змеи, Коатли и их улучшения преобразовываются в Костяных драконов"),
    ("fizmig:5.1/ПОЛУЧЕНИЕ_СУЩЕСТВ", "все драконы (Зелёный, Красный, Костяной, Сказочный, Ржавый и Лазурный), Гидры, "
                                     "Морские змеи и их улучшения преобразовываются в Костяных драконов"),
]
TO_SKELETON = [
    ("fizmig:6.1/НЕКРОПОЛИС", "Позволяет преобразовывать существ героя-гостя в Скелетов"),
    ("fizmig:5.1/ПОЛУЧЕНИЕ_СУЩЕСТВ", "Все остальные существа преобразовываются в Скелетов"),
]
STATS = [  # (the column, the question in Russian and in English, the word of the answer)
    ("Атака", "Какая атака будет у отряда «{ru}» после Преобразователя скелетов?",
     "What attack will a stack of “{en}” have after the Skeleton Transformer?", "атака"),
    ("Защита", "Какая защита будет у отряда «{ru}» после Преобразователя скелетов?",
     "What defense will a stack of “{en}” have after the Skeleton Transformer?", "защита"),
    ("Здоровье", "Сколько здоровья будет у каждого существа отряда «{ru}» после Преобразователя скелетов?",
     "How much health will each creature of a stack of “{en}” have after the Skeleton Transformer?", "здоровье"),
    ("Скорость", "Какая скорость будет у отряда «{ru}» после Преобразователя скелетов?",
     "What speed will a stack of “{en}” have after the Skeleton Transformer?", "скорость"),
]
GRAIL = ("Что даёт строение Грааля в городе, где нанимают существо «{ru}»?",
         "What does the Grail structure give in the town where the creature “{en}” is recruited?")


def town_rows(corpus):
    """{town table: [(entity id, row)]}: the creatures of each town's table in FizMiG 3.1."""
    return {doc_id: [(row.entity, row) for unit, _ in corpus.tables(doc_id) for row in unit.rows
                     if (row.entity or "").startswith("creature:")] for doc_id in TOWNS}


def name_of(row):
    return plain(cell(row.cells[0]))


def grail_question(corpus, doc_id, row):
    town, names, quote, page = TOWNS[doc_id]
    creature = name_of(row)
    evidence = [corpus.evidence(doc_id, f"{cell(row.cells[0])} | {cell(row.cells[1])}", "город существа"),
                corpus.evidence(GRAIL_DOC, quote, "строение Грааля")]
    if page:
        evidence.append(corpus.evidence(page, "Строение Грааля", "строение Грааля"))
    answer = f"{creature} — существо города {town}; его строение Грааля — {quote}."
    return {"answer": answer, "expect_names": [names], "evidence": evidence}


def stat_row(corpus, entity):
    """(doc_id, columns, row) of a creature in the FizMiG 3.1 tables."""
    return corpus.rows("fizmig:3.1", "creature")[entity]


def transformer_question(corpus, row, stat, bone):
    target = "creature:bone-dragon" if bone else "creature:skeleton"
    doc_id, columns, trow = stat_row(corpus, target)
    at = column(columns, stat[0])
    value = int(trow.cells[at])
    fact = f"{stat[3]}: {name_of(trow)}"
    evidence = [corpus.evidence(d, q, "превращение") for d, q in (TO_BONE_DRAGON if bone else TO_SKELETON)]
    evidence.append(corpus.evidence(doc_id, " | ".join(cell(c) for c in trow.cells[:at + 1]), fact))
    if bone:
        pair = card_stats(corpus, "Костяной дракон", "Призрачный дракон", (9, 14))
        if pair:
            evidence.append(corpus.evidence(pair[0], pair[1], fact))
    becomes = "Костяного дракона" if bone else "Скелета"
    answer = f"{name_of(row)} превращается в {becomes}: {stat[3]} {value}."
    return {"answer": answer, "expect": [value], **({"expect_names": [["Костяной дракон"]]} if bone else {}),
            "evidence": evidence}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build the two-hop set whose second link the question does not name")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    corpus = Corpus([d for p in SOURCES for d in read_jsonl(p)], list(read_jsonl(ENTITIES)))
    rng = random.Random(SEED)
    towns = town_rows(corpus)
    questions = []
    for doc_id, rows in towns.items():  # town_grail: two creatures of each town
        for entity, row in rng.sample([(e, r) for e, r in rows if e not in LEFT_OUT], 2):
            en = corpus.entities[entity]["en"]
            questions.append({"category": "town_grail", "question": GRAIL[0].format(ru=name_of(row)),
                              "question_en": GRAIL[1].format(en=en), "version": None,
                              **grail_question(corpus, doc_id, row), "entities": [entity]})
    everyone = {e: r for rows in towns.values() for e, r in rows}
    everyone.update({e: r for e, (_, _, r) in corpus.rows("fizmig:3.1/Нейтральные_существа", "creature").items()})
    skeletons = sorted(e for d, rows in towns.items() if d != "fizmig:3.1/Существа_Некрополиса"
                       for e, _ in rows if e not in LEFT_OUT and e not in BONE_DRAGON)
    subjects = [(e, True) for e in BONE_DRAGON] + [(e, False) for e in rng.sample(skeletons, len(BONE_DRAGON))]
    for n, (entity, bone) in enumerate(subjects):  # transformer: the stat asked goes round
        stat = STATS[n % len(STATS)]
        row = everyone[entity]
        en = corpus.entities[entity]["en"]
        questions.append({"category": "transformer", "question": stat[1].format(ru=name_of(row)),
                          "question_en": stat[2].format(en=en), "version": None,
                          **transformer_question(corpus, row, stat, bone), "entities": [entity]})
    questions = [{"id": f"h{n:03d}", **q} for n, q in enumerate(questions, 1)]
    head = ("# Two-hop questions whose second link the question does not name, built by scripts/build_hops.py\n"
            "#. Do not edit by hand: change the script and rebuild.\n")
    Path(args.out).write_text(head + yaml.safe_dump({"questions": questions}, allow_unicode=True, sort_keys=False,
                                                    width=120), encoding="utf-8")
    for category in ("town_grail", "transformer"):
        print(f"{category}: {sum(1 for q in questions if q['category'] == category)} questions")
    print(f"{len(questions)} questions -> {args.out}")


if __name__ == "__main__":
    main()
