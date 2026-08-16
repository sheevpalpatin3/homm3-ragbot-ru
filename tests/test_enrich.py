from h3rag.enrich.entities import Registry, add_glossary, name_variants, norm
from h3rag.enrich.tagger import Tagger, fizmig_number, longest_prefix
from h3rag.normalize.schema import Block, Document, TableRow

CFG = {
    "default_versions": ["SoD", "HotA"],
    "fizmig_section_types": {"3.1": "creature", "3": "creature", "10.13": "changelog", "10": "misc"},
    "fizmig_versions": [
        {"number": "10.13", "versions": ["HotA"]},
        {"title_regex": "(?i)причал", "versions": ["HotA"]},
    ],
    "hota_doc_types": [{"path": "^cove/units/", "type": "creature"}],
}
GLOSSARY = [
    {"en": "Archangel", "category": "СУЩЕСТВА", "hota": "Архангел", "variants": ["Архангел"],
     "older_translations": 12, "page": 663},
    {"en": "Haspid", "category": "СУЩЕСТВА", "hota": "Аспид", "variants": ["Аспид"],
     "older_translations": 0, "page": 663},
    {"en": "Castle", "category": "ГОРОДА", "hota": "Замок", "variants": ["Замок"], "older_translations": 12, "page": 641},
    {"en": "Castle", "category": "СТРОЕНИЯ", "hota": "Замок", "variants": ["Замок"], "older_translations": 12, "page": 642},
]
TYPES = {"СУЩЕСТВА": "creature", "ГОРОДА": "town", "СТРОЕНИЯ": "building"}


def registry():
    r = Registry()
    add_glossary(r, GLOSSARY, TYPES, ["SoD", "HotA"])
    return r


def test_entries_without_an_english_name_stay_separate():
    entries = [
        {"en": "-", "category": "СПОСОБНОСТИ СУЩЕСТВ", "hota": "Шпионаж", "variants": ["Шпионы"],
         "older_translations": 3, "page": 677},
        {"en": "(Слабость Стрекоз)", "category": "СПОСОБНОСТИ СУЩЕСТВ", "hota": "Ослабляющая атака",
         "variants": ["(нет этой способности)", "Ослабляют противника"], "older_translations": 3, "page": 677},
    ]
    r = Registry()
    add_glossary(r, entries, {"СПОСОБНОСТИ СУЩЕСТВ": "creature_ability"}, ["SoD", "HotA"])
    spying = r.entities["creature_ability:shpionazh"]
    weakening = r.entities["creature_ability:oslablyayushchaya-ataka"]
    assert spying.en is None and spying.aliases == ["Шпионаж", "Шпионы"]
    assert weakening.aliases == ["Ослабляющая атака", "Ослабляют противника"]  # the notes are dropped


def test_norm_and_variants():
    assert norm("[HotA] Ёж » ") == "еж"
    assert norm("Мечник (Рыцарь)") == "мечник (рыцарь)"  # brackets are part of the name
    assert name_variants("Мечник (Рыцарь)") == ["Мечник (Рыцарь)", "Мечник", "Рыцарь"]
    assert name_variants("Тирис / Турис") == ["Тирис", "Турис"]


def test_glossary_entities_and_hota_only_versions():
    r = registry()
    assert r.entities["creature:archangel"].versions == ["SoD", "HotA"]
    assert r.entities["creature:haspid"].versions == ["HotA"]  # no pre-HotA translation
    assert "Archangel" in r.entities["creature:archangel"].aliases


def test_lookup_prefers_the_document_type_when_ambiguous():
    r = registry()
    assert r.lookup("Замок") is None  # town or building: ambiguous
    assert r.lookup("Замок", prefer_type="town").id == "town:castle"
    assert r.lookup("[HotA] Аспид").id == "creature:haspid"


def test_section_number_rules():
    assert fizmig_number("fizmig:3.1/Существа_Замка") == "3.1"
    assert fizmig_number("fizmig:10.5~2") == "10.5"
    assert longest_prefix("3.1", CFG["fizmig_section_types"]) == "creature"
    assert longest_prefix("10.13", CFG["fizmig_section_types"]) == "changelog"
    assert longest_prefix("10.4", CFG["fizmig_section_types"]) == "misc"


def test_tagging_a_fizmig_document():
    table = Block("table", columns=["Существо", "Здоровье"],
                  rows=[TableRow(["Архангел", "250"]), TableRow(["[HotA] Аспид", "300"]), TableRow(["Итого", ""])])
    doc = Document("fizmig:3.1/Существа_Причала", "fizmig", "2.94", "ru", "Существа Причала",
                   ["III АРМИЯ", "3.1 Существа", "Существа Причала"], blocks=[table])
    Tagger(CFG, registry(), {}).tag(doc)
    assert doc.entity_type == "creature"
    assert doc.versions == ["HotA"]  # title rule: a HotA town
    assert [r.entity for r in table.rows] == ["creature:archangel", "creature:haspid", None]
    assert doc.entities == ["creature:archangel", "creature:haspid"]


def test_tagging_a_hota_document_sets_entity_and_aliases():
    r = registry()
    doc = Document("hota_doc:en:cove/units/haspid", "hota_doc", "2026-10-17", "en", "Haspid", ["Cove", "Units", "Haspid"])
    Tagger(CFG, r, {"cove/units/haspid": "creature:haspid"}).tag(doc)
    assert doc.entity_type == "creature" and doc.versions == ["HotA"]
    assert doc.entity_name == "Аспид" and "Haspid" in doc.aliases


def _doc(title, path, blocks):
    return Document("fizmig:x", "fizmig", "2.94", "ru", title, path, blocks=blocks)


def test_title_marks_from_split_title_and_inline_icon():
    from h3rag.enrich.tagger import title_marks
    split = _doc("6. ИСПРАВЛЕННЫЕ БАГИ И ОШИБКИ", ["X"], [
        Block("paragraph", "6."), Block("heading", "ИСПРАВЛЕННЫЕ БАГИ И ОШИБКИ", versions=["SoD"]),
        Block("paragraph", "Текст.")])
    assert title_marks(split) == ["SoD"]
    inline = _doc("Дыхание драконов, Огненных птиц и Механиков", ["X"], [
        Block("heading", "Дыхание драконов, Огненных птиц и"),
        Block("paragraph", "Механиков Помимо сложностей с разворотом", versions=["HotA"])])
    assert title_marks(inline) == []  # the icon marks one word, not the section
    tower = _doc("БАШНЯ", ["VI", "6.2", "БАШНЯ"], [Block("heading", "БАШНЯ", versions=["HotA"])])
    assert title_marks(tower) == ["HotA"]


def test_subsections_inherit_the_section_icon():
    from h3rag.enrich.tagger import inherit_title_versions
    parent = _doc("8.4 Редактор шаблонов", ["VIII", "8.4 Редактор шаблонов"],
                  [Block("heading", "8.4 Редактор шаблонов", versions=["HotA"])])
    child = _doc("НАСТРОЙКИ ЗОНЫ", ["VIII", "8.4 Редактор шаблонов", "НАСТРОЙКИ ЗОНЫ"],
                 [Block("heading", "НАСТРОЙКИ ЗОНЫ"), Block("paragraph", "...")])
    other = _doc("8.1 Основы", ["VIII", "8.1 Основы"], [Block("heading", "8.1 Основы")])
    for d in (parent, child, other):
        d.versions = ["SoD", "HotA"]
    inherit_title_versions([parent, child, other])
    assert child.versions == ["HotA"] and other.versions == ["SoD", "HotA"]


def test_word_endings_do_not_matter_to_the_stem_key():
    from h3rag.enrich.entities import stem_key
    assert stem_key("Адские гончие") == stem_key("Адская гончая") == "адск гонч"
    assert stem_key("Грифоны") == stem_key("Грифон")
    assert stem_key("Полурослики-гренадёры") == stem_key("Полурослик-гренадёр")


MORE = [
    {"en": "Spell Book", "category": "АРТЕФАКТЫ", "hota": "Книга заклинаний", "variants": ["Книга магии"],
     "older_translations": 3, "page": 640},
    {"en": "Griffin", "category": "СУЩЕСТВА", "hota": "Грифон", "variants": ["Грифон"], "older_translations": 3, "page": 663},
    {"en": "Leadership", "category": "НАВЫКИ", "hota": "Лидерство", "variants": [], "older_translations": 3, "page": 650},
    {"en": "Luck", "category": "НАВЫКИ", "hota": "Удача", "variants": [], "older_translations": 3, "page": 650},
]
MORE_TYPES = {**TYPES, "АРТЕФАКТЫ": "artifact", "НАВЫКИ": "skill"}


def test_two_names_in_a_cell_and_plural_names_resolve_within_a_type():
    r = Registry()
    add_glossary(r, GLOSSARY + MORE, MORE_TYPES, ["SoD", "HotA"])
    assert r.lookup_prefix("Книга заклинаний* Книга магии (примечание", "artifact").id == "artifact:spell-book"
    assert r.lookup_prefix("Книга заклинаний Книга магии", "creature") is None  # only the document's type
    assert r.segment("Грифоны", ["creature"]) == ["creature:griffin"]
    assert r.segment("Лидерство [SoD] Удача", ["skill"]) == ["skill:leadership", "skill:luck"]
    assert r.find("Грифоны", ["skill"]) is None


def test_a_shared_name_goes_to_the_entity_whose_own_name_it_is():
    r = Registry()
    add_glossary(r, [
        {"en": "Archer", "category": "СУЩЕСТВА", "hota": "Арбалетчик", "variants": ["Лучник"],
         "older_translations": 3, "page": 663},
        {"en": "Marksman", "category": "СУЩЕСТВА", "hota": "Искусный арбалетчик", "variants": ["Арбалетчик"],
         "older_translations": 3, "page": 663},
    ], TYPES, ["SoD", "HotA"])
    assert r.lookup("Арбалетчик", prefer_type="creature").id == "creature:archer"  # the HotA name beats an old alias
    assert r.segment("Арбалетчики", ["creature"]) == ["creature:archer"]


def test_tagging_links_two_name_keys_and_hero_references():
    r = Registry()
    add_glossary(r, GLOSSARY + MORE, MORE_TYPES, ["SoD", "HotA"])
    cfg = {**CFG, "fizmig_section_types": {**CFG["fizmig_section_types"], "4.1": "artifact"},
           "row_refs": [{"doc_prefix": "fizmig:1.2/", "columns": {"Специализация": ["creature"],
                                                                   "Вторичные навыки": ["skill"]}}]}
    artifacts = Block("table", columns=["Артефакт", "Цена"], rows=[TableRow(["Книга заклинаний Книга магии", "500"])])
    heroes = Block("table", columns=["Имя героя", "Специализация", "Вторичные навыки"],
                   rows=[TableRow(["Эдрик", "Грифоны", "Лидерство Удача"])])
    a = Document("fizmig:4.1", "fizmig", "2.94", "ru", "4.1 Артефакты", ["IV", "4.1 Артефакты"], blocks=[artifacts])
    h = Document("fizmig:1.2/ЗАМОК._Рыцари", "fizmig", "2.94", "ru", "ЗАМОК. Рыцари", ["I", "1.2", "ЗАМОК. Рыцари"],
                 blocks=[heroes])
    tagger = Tagger(cfg, r, {})
    tagger.tag(a)
    tagger.tag(h)
    assert artifacts.rows[0].entity == "artifact:spell-book"
    assert heroes.rows[0].refs == {"Специализация": ["creature:griffin"],
                                   "Вторичные навыки": ["skill:leadership", "skill:luck"]}
