"""Synthetic multi-hop questions built from the entity graph.

    uv run python scripts/build_synthetic.py        # -> eval/golden/synthetic.yaml

The golden set has 15 multi-hop questions: too few for a confidence interval to
show a change. These are built by code from the heroes' specialties, the way
q119-q121, q126 and q131 were written by hand:
- spec_creature  "Какая скорость у существ, на которых специализируется <герой>?"
  hop 1: the specialty (the hero's row in FizMiG 1.2 with its refs, the
  hero in the 1.3 table, the hero's HotA page); hop 2: the speed of the creature
  and of its upgrade (3.1, 7.2, the unit's HotA page); the rule: the specialty
  adds +1 to both (1.3, 2.2). Only the heroes of the 1.3 table that follows the
  general rule: the others have bonuses of their own.
- spec_spell     "Сколько маны стоит заклинание, на котором специализируется <герой>?"
  hop 1: the specialty (1.2, 1.3, the HotA page); hop 2: the spell's cost (2.1).
The answer is computed here. Every fact carries quotes found in the corpus, in
the golden-set format, so the labels, the metrics and
the judge work on these questions as on the golden ones. The heroes of the
golden multi-hop questions are left out: the two sets do not repeat each other.
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

from h3rag.chunk.units import document_units
from h3rag.evaluation.labels import quote_spans
from h3rag.jsonl import read_jsonl

OUT = Path("eval/golden/synthetic.yaml")
SOURCES = ["data/normalized/fizmig.jsonl", "data/normalized/hota_doc.jsonl"]
ENTITIES = "data/normalized/entities.jsonl"
GOLDEN = "eval/golden/questions.yaml"
CREATURE_SPECS = "fizmig:1.3/Специалисты_по_существам"
SPELL_SPECS = "fizmig:1.3/Специалисты_по_заклинаниям"
SPEED_RULE = [  # where the corpus states the +1 of a creature specialty
    (CREATURE_SPECS, "повышает скорость профильного существа в армии, включая улучшенное, на 1"),
    (CREATURE_SPECS, "Общим бонусом для специализаций по существам является повышение скорости на 1"),
    ("fizmig:2.2/МЕДЛИТЕЛЬНОСТЬ", "Специализация по существу (+1 к скорости профильных существ)"),
]
EXCLUDED = {"hero:roland-castle": "in SoD the specialty works on Crusaders only (1.3, footnote 3)"}
TEMPLATES = {
    "spec_creature": ("Какая скорость у существ, на которых специализируется {ru}?",
                      "What speed do the creatures {en} specializes in have?"),
    "spec_spell": ("Сколько маны стоит заклинание, на котором специализируется {ru}?",
                   "How much mana does the spell {en} specializes in cost?"),
}


def cell(text):
    """A cell as the renderer writes it into the document text."""
    return text.replace("|", "/").replace("\n", " ").strip()


def plain(name):
    """A name without a disambiguation: "Roland (Castle)" -> "Roland"."""
    return re.sub(r"\s*\([^)]*\)", "", name).strip()


class Corpus:
    def __init__(self, docs, entities):
        self.docs = {d["doc_id"]: d for d in docs}
        self.entities = {e["id"]: e for e in entities}
        self.units = {}

    def tables(self, doc_id):
        """[(unit, columns)] of the tables of a document: a table without a header continues the one before it."""
        if doc_id not in self.units:
            self.units[doc_id], columns = [], None
            for unit in document_units(self.docs[doc_id]):
                if unit.kind == "table":
                    columns = unit.columns or columns
                    self.units[doc_id].append((unit, columns))
        return self.units[doc_id]

    def evidence(self, doc_id, quote, fact):
        """An evidence item; the quote must be in the document."""
        if not quote_spans(self.docs[doc_id]["text"], quote):
            raise SystemExit(f"quote not in {doc_id}: «{quote}»")
        return {"doc_id": doc_id, "quote": quote, "fact": fact}

    def rows(self, section, entity_type):
        """{entity id: (doc_id, columns, row)}: the first row of every entity in the tables of a FizMiG section."""
        out = {}
        for doc_id in self.docs:
            if doc_id == section or doc_id.startswith(section + "/"):
                for unit, columns in self.tables(doc_id):
                    for row in unit.rows:
                        if (row.entity or "").startswith(entity_type + ":"):
                            out.setdefault(row.entity, (doc_id, columns, row))
        return out

    def page(self, entity):
        """The Russian HotA documentation page of an entity, or None."""
        return next((d for d in self.docs.values() if d["source"] == "hota_doc" and d["lang"] == "ru"
                     and d["entity_type"] == entity["type"] and d["entities"] == [entity["id"]]), None)


def column(columns, name):
    leaves = [c.split(" / ")[-1].strip() for c in columns or []]
    return leaves.index(name) if name in leaves else None


def upgrade_of(corpus, doc_id, columns, row):
    """The row after a creature's row when it is of the same level: the upgrade in a town's table."""
    level = column(columns, "Ур")
    rows = [r for unit, _ in corpus.tables(doc_id) for r in unit.rows if (r.entity or "").startswith("creature:")]
    at = rows.index(row)
    nxt = rows[at + 1] if at + 1 < len(rows) else None
    return nxt if nxt is not None and nxt.cells[level].strip() == row.cells[level].strip() else None


def hero_names(entity):
    """The hero's Russian names, its own name first: an alias may be another hero's name (Риланд: «Роланд»)."""
    aliases = sorted({plain(a) for a in entity.get("aliases") or [] if re.search(r"[а-яё]", a, re.I)}, key=len, reverse=True)
    return [plain(entity["name"])] + [a for a in aliases if a != plain(entity["name"])]


def in_heroes_cell(corpus, doc_id, heroes_col, entity, tables=None):
    """(unit, row, quote) of the row whose heroes cell names the hero: the quote runs to the hero's name."""
    for name in hero_names(entity):
        rx = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)")
        for ti, (unit, _) in enumerate(corpus.tables(doc_id)):
            if tables is not None and ti not in tables:
                continue
            for row in unit.rows:
                m = rx.search(cell(row.cells[heroes_col])) if heroes_col < len(row.cells) else None
                if m:
                    quote = " | ".join([cell(c) for c in row.cells[:heroes_col]] + [cell(row.cells[heroes_col])[:m.end()]])
                    return unit, row, quote
    return None


def specialty_evidence(corpus, hero, doc_id, row, specs):
    """The alternatives of the "специализация" fact: the hero's row, the 1.3 row, the HotA page."""
    out = [corpus.evidence(doc_id, f"{cell(row.cells[0])} | {cell(row.cells[1])}", "специализация")]
    if specs:
        out.append(corpus.evidence(specs[0], specs[1], "специализация"))
    page = corpus.page(hero)
    m = re.search(r"Специализация: [^\n.]*\.", page["text"]) if page else None
    if m:
        out.append(corpus.evidence(page["doc_id"], m.group(0), "специализация"))
    return out


def speed_evidence(corpus, creature, doc_id, columns, row, speed, pair):
    """The alternatives of a creature's speed: its 3.1 row, the 7.2 card of its pair, its HotA page."""
    at = column(columns, "Скорость")
    quote = " | ".join(cell(c) for c in row.cells[:at + 1])
    out = [corpus.evidence(doc_id, quote, creature["fact"])]
    if pair:
        out.append(corpus.evidence(pair[0], pair[1], creature["fact"]))
    page = corpus.page(creature)
    m = re.search(r"Скорость: (\d+)\.", page["text"]) if page else None
    if m and int(m.group(1)) == speed:
        out.append(corpus.evidence(page["doc_id"], m.group(0), creature["fact"]))
    return out


def card_stats(corpus, base, upgrade, speeds):
    """(doc_id, quote) of the 7.2 card of a base creature and its upgrade: "Атака: 8 9 ... Скорость: 6 9"."""
    head = re.compile(r"Уровень:\s+\d+\s+" + re.escape(base) + r"\s*/\s*" + re.escape(upgrade) + r"\b")
    stats = re.compile(r"Атака:\s+\S+\s+\S+\s+Защита:\s+\S+\s+\S+\s+Здоровье:\s+\S+\s+\S+\s+Скорость:\s+(\d+)\s+(\d+)")
    for doc_id, doc in corpus.docs.items():
        if not doc_id.startswith("fizmig:7.2/"):
            continue
        h = head.search(doc["text"])
        m = stats.search(doc["text"], h.end()) if h else None
        if m and (int(m.group(1)), int(m.group(2))) == speeds:
            return doc_id, " ".join(m.group(0).split())
    return None


def creature_question(corpus, hero, doc_id, row, creatures):
    ref = row.refs["Специализация"][0]
    cdoc, columns, crow = creatures[ref]
    up = upgrade_of(corpus, cdoc, columns, crow)
    if up is None:
        return None, f"{ref}: not a base creature with an upgrade"
    standard = in_heroes_cell(corpus, CREATURE_SPECS, 2, hero, tables={0})
    if standard is None:
        return None, "not in the 1.3 table of the general rule"
    names = cell(standard[1].cells[0])
    if not (names.startswith(plain(cell(crow.cells[0]))) and names.endswith(plain(cell(up.cells[0])))):
        return None, f"the 1.3 row names {names!r}, not {crow.cells[0]!r} and {up.cells[0]!r}"
    at = column(columns, "Скорость")
    base, upgrade = corpus.entities[crow.entity], corpus.entities[up.entity]
    base["fact"], upgrade["fact"] = plain(cell(crow.cells[0])), plain(cell(up.cells[0]))  # FizMiG's spelling
    s, u = int(crow.cells[at]), int(up.cells[at])
    pair = card_stats(corpus, cell(crow.cells[0]), cell(up.cells[0]), (s, u))
    rule = [corpus.evidence(d, q, "бонус специализации") for d, q in SPEED_RULE]
    page = corpus.page(hero)
    m = re.search(r"Увеличивает скорость[^.\n]*на 1", page["text"]) if page else None
    if m:
        rule.append(corpus.evidence(page["doc_id"], m.group(0), "бонус специализации"))
    evidence = (specialty_evidence(corpus, hero, doc_id, row, (CREATURE_SPECS, standard[2]))
                + speed_evidence(corpus, base, cdoc, columns, crow, s, pair)
                + speed_evidence(corpus, upgrade, cdoc, columns, up, u, pair) + rule)
    answer = (f"{plain(hero['name'])} специализируется на существах {base['fact']} и {upgrade['fact']}: специализация "
              f"даёт +1 к скорости. {base['fact']}: {s} + 1 = {s + 1}; {upgrade['fact']}: {u} + 1 = {u + 1}.")
    return {"answer": answer, "expect": [s + 1, u + 1], "evidence": evidence,
            "entities": [hero["id"], base["id"], upgrade["id"]]}, None


def spell_question(corpus, hero, doc_id, row, spells):
    ref = row.refs["Специализация"][0]
    sdoc, columns, srow = spells[ref]
    at = column(columns, "Цена")
    cost = srow.cells[at].strip()
    if not cost.isdigit():
        return None, f"{ref}: cost {cost!r} is not one number"
    specs = in_heroes_cell(corpus, SPELL_SPECS, 1, hero)
    name = cell(row.cells[1])  # the specialty as the hero's row names it
    if plain(name) not in plain(cell(srow.cells[0])):
        return None, f"the specialty {name!r} is not the spell's name {cell(srow.cells[0])!r}: linked by an alias"
    evidence = (specialty_evidence(corpus, hero, doc_id, row, (SPELL_SPECS, specs[2]) if specs else None)
                + [corpus.evidence(sdoc, " | ".join(cell(c) for c in srow.cells[:at + 1]), f"цена: {name}")])
    answer = f"{plain(hero['name'])} — специалист по заклинанию {name}; оно стоит {cost} маны."
    return {"answer": answer, "expect": [int(cost)], "evidence": evidence, "entities": [hero["id"], ref]}, None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build the synthetic multi-hop set from the heroes' specialties")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    corpus = Corpus([d for p in SOURCES for d in read_jsonl(p)], list(read_jsonl(ENTITIES)))
    golden = yaml.safe_load(Path(GOLDEN).read_text(encoding="utf-8"))["questions"]
    taken = {e for q in golden if q["category"] == "multi_hop" for e in q.get("entities") or [] if e.startswith("hero:")}
    heroes = corpus.rows("fizmig:1.2", "hero")
    creatures, spells = corpus.rows("fizmig:3.1", "creature"), corpus.rows("fizmig:2.1", "spell")

    built, skipped = {name: [] for name in TEMPLATES}, []
    for hero_id, (doc_id, _, row) in sorted(heroes.items()):
        refs = row.refs.get("Специализация") or []
        kind = refs[0].split(":")[0] if len(refs) == 1 else None
        template = {"creature": "spec_creature", "spell": "spec_spell"}.get(kind)
        if template is None:
            continue
        hero = corpus.entities[hero_id]
        if hero_id in taken or hero_id in EXCLUDED or "[" in row.cells[1]:
            reason = ("a golden multi-hop question" if hero_id in taken else EXCLUDED.get(hero_id)
                      or f"a version mark in the specialty {row.cells[1]!r}")
            skipped.append((template, hero_id, reason))
            continue
        make = creature_question if template == "spec_creature" else spell_question
        q, why = make(corpus, hero, doc_id, row, creatures if template == "spec_creature" else spells)
        if q is None:
            skipped.append((template, hero_id, why))
            continue
        ru, en = TEMPLATES[template]
        built[template].append({"category": template, "question": ru.format(ru=plain(hero["name"])),
                                "question_en": en.format(en=plain(hero["en"])), "version": None, **q})

    questions, n = [], 0
    for template in TEMPLATES:
        for q in built[template]:
            n += 1
            questions.append({"id": f"s{n:03d}", **q})
    head = ("# Synthetic multi-hop questions, built by scripts/build_synthetic.py from the heroes' specialties\n"
            "#. Do not edit by hand: change the script and rebuild.\n")
    Path(args.out).write_text(head + yaml.safe_dump({"questions": questions}, allow_unicode=True, sort_keys=False,
                                                    width=120), encoding="utf-8")
    for template, qs in built.items():
        print(f"{template}: {len(qs)} questions")
    for template, hero_id, why in skipped:
        print(f"  skipped {template} {hero_id}: {why}")
    print(f"{len(questions)} questions -> {args.out}")


if __name__ == "__main__":
    main()
