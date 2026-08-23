"""Questions the way players write them — slang, typos, ellipses, version phrases, the rewrite."""
import importlib.util

import pytest
import yaml

from h3rag.config import load_config
from h3rag.retrieve.entities import EntityMatcher, FuzzyNames, edits, forms
from h3rag.retrieve.hybrid import query_language
from h3rag.retrieve.slang import CanonicalQuery, TermSlang, load_slang
from h3rag.retrieve.versions import VersionDetector

needs_spacy = pytest.mark.skipif(not importlib.util.find_spec("spacy"), reason="spaCy not installed")

ENTITIES = [
    {"id": "creature:archangel", "type": "creature", "name": "Архангел", "en": "Archangel", "aliases": []},
    {"id": "creature:phoenix", "type": "creature", "name": "Феникс", "en": "Phoenix", "aliases": []},
    {"id": "creature:vampire", "type": "creature", "name": "Вампир", "en": "Vampire", "aliases": []},
    {"id": "creature:vampire-lord", "type": "creature", "name": "Вампир-лорд", "en": "Vampire Lord", "aliases": []},
    {"id": "creature:red-dragon", "type": "creature", "name": "Красный дракон", "en": "Red Dragon", "aliases": []},
    {"id": "creature:green-dragon", "type": "creature", "name": "Зелёный дракон", "en": "Green Dragon", "aliases": []},
    {"id": "creature:gold-golem", "type": "creature", "name": "Золотой голем", "en": "Gold Golem", "aliases": []},
    {"id": "creature:nix", "type": "creature", "name": "Никс", "en": "Nix", "aliases": []},
    {"id": "creature:nix-warrior", "type": "creature", "name": "Никс-воин", "en": "Nix Warrior", "aliases": []},
    {"id": "hero:dracon", "type": "hero", "name": "Дракон", "en": "Dracon", "aliases": []},
    {"id": "skill:fire-magic", "type": "skill", "name": "Магия огня", "en": "Fire Magic", "aliases": []},
]
TYPES = {"creature", "hero", "skill"}
SLANG = [{"alias": "арх", "ids": ["creature:archangel"]},
         {"alias": "вампы", "ids": ["creature:vampire", "creature:vampire-lord"]},
         {"alias": "огонь", "ids": ["skill:fire-magic"]}]  # a common word: left out


def named(matcher, text):
    a = matcher.analyze(text)
    return [(i, a["named"][i]) for i in a["ids"]]


@pytest.fixture(scope="module")
def matcher():
    m = EntityMatcher(ENTITIES, TYPES, common={"огонь"}, slang=SLANG, ellipsis=True)
    corpus = {"сколько", "стоит", "здоровья", "кто", "быстрее", "красный", "или", "зеленый", "дракон", "у"}
    m.fuzzy = FuzzyNames(m.name_words(), terms=corpus, corpus_words=corpus)
    return m


@needs_spacy
def test_slang_names_its_entities_and_the_official_name_stays_a_name(matcher):
    assert named(matcher, "сколько хп у арха") == [("creature:archangel", "slang")]
    assert named(matcher, "Сколько здоровья у Архангела?") == [("creature:archangel", "name")]
    assert named(matcher, "где нанять вампов") == [("creature:vampire", "slang"), ("creature:vampire-lord", "slang")]
    assert matcher.find("Что даёт огонь?") == []  # a slang word that is a common word of the corpus fires on nothing


@needs_spacy
def test_a_misspelt_name_is_read_as_the_name_and_an_ordinary_word_is_not(matcher):
    assert named(matcher, "Сколько стоит Фегикс?") == [("creature:phoenix", "typo")]
    assert named(matcher, "Сколько здоровья у Арханнела?") == [("creature:archangel", "typo")]
    assert named(matcher, "Скодько стоит Архангел?") == [("creature:archangel", "name")]  # "скодько" stays itself
    assert matcher.find("Сколько стоит Феникс?") == ["creature:phoenix"]


def test_edits_count_a_swap_of_neighbours_as_one():
    assert edits("феникс", "фениск", 2) == 1 and edits("феникс", "фегикс", 2) == 1
    assert edits("архангел", "арханнела", 2) == 2 and edits("архангел", "зомби", 2) == 3  # past the limit
    assert "андала" in forms("андал") and "кобольдов" in forms("кобольд")


@needs_spacy
def test_an_ellipsis_names_both_and_a_compound_is_no_ellipsis(matcher):
    assert named(matcher, "кто быстрее красный или зеленый дракон") == [
        ("creature:red-dragon", "ellipsis"), ("creature:green-dragon", "name")]
    assert matcher.find("Что умеют Никс и Никс-воин?") == ["creature:nix", "creature:nix-warrior"]


@needs_spacy
def test_a_hero_named_like_a_word_of_longer_names_is_not_read_after_an_adjective(matcher):
    assert matcher.find("Сколько здоровья у Кристаллического дракона?") == []  # not the hero Дракон
    assert matcher.find("Какая специализация у героя Дракон?") == ["hero:dracon"]


@needs_spacy
def test_a_name_the_stemmer_cuts_unevenly_meets_its_oblique_cases(matcher):
    assert matcher.find("Золотой голем") == matcher.find("сколько хп у золотого голема") == ["creature:gold-golem"]


class Echo:
    """A retriever that remembers the query it got."""
    kind, collections = "echo", []

    def __init__(self):
        self.queries = []

    def retrieve(self, query, **options):
        self.queries.append(query)
        return []


@needs_spacy
def test_the_rewrite_adds_canonical_names_in_the_language_of_the_question(matcher):
    terms = TermSlang([{"slang": "хп", "means": "здоровье"}])
    canon = CanonicalQuery(Echo(), matcher, terms)
    canon.retrieve("сколько хп у арха")
    assert canon.retriever.queries[-1] == "сколько хп у арха (Архангел; здоровье)"
    assert canon.last_analysis["entities"] == ["creature:archangel"]
    canon.retrieve("who is faster red or green dragon")
    assert canon.retriever.queries[-1] == "who is faster red or green dragon (Red Dragon)"  # English stays English
    canon.retrieve("Сколько здоровья у Архангела?")
    assert canon.retriever.queries[-1] == "Сколько здоровья у Архангела?"  # named as the registry names it: as it was


def test_term_slang_skips_common_words_and_names():
    terms = TermSlang([{"slang": "хп", "means": "здоровье"}, {"slang": "мана", "means": "очки заклинаний"},
                       {"slang": "поле", "means": "поле боя"}], common={"поле"}, taken={"мана"})
    assert terms.meanings_of("сколько хп и маны на поле") == ["здоровье"]


def test_slang_is_resolved_by_official_names(tmp_path):
    path = tmp_path / "slang.yaml"
    path.write_text(yaml.safe_dump({"entities": [{"alias": "вампы", "names": ["Вампир", "Вампир-лорд"]}],
                                    "terms": [{"slang": "хп", "means": "здоровье"}]}, allow_unicode=True),
                    encoding="utf-8")
    aliases, terms = load_slang(path, ENTITIES)
    assert aliases == [{"alias": "вампы", "ids": ["creature:vampire", "creature:vampire-lord"]}]
    assert terms == [{"slang": "хп", "means": "здоровье"}]
    path.write_text(yaml.safe_dump({"entities": [{"alias": "x", "names": ["Нет такого"]}]}, allow_unicode=True),
                    encoding="utf-8")
    with pytest.raises(SystemExit):
        load_slang(path, ENTITIES)


def test_a_question_with_any_cyrillic_is_russian():
    assert query_language("Кто написал музыку к Heroes of Might and Magic III?") == "ru"
    assert query_language("Haste в HotA") == "ru"
    assert query_language("What does the Haste spell do?") == "en"


def test_players_name_versions_their_way():
    detector = VersionDetector(load_config("configs/retrieval.yaml")["versions"]["patterns"])
    for phrase in ("в соде", "в сод", "в шадоу", "в оригинале", "в оригинальной игре", "в RoE", "в ванилле"):
        assert detector.detect(f"Какой прирост у Грифонов {phrase}?") == "SoD", phrase
    for phrase in ("в хоте", "в хотке", "в HotA"):
        assert detector.detect(f"Какой прирост у Грифонов {phrase}?") == "HotA", phrase
    for text in ("Что содержит Сундук?", "оригинальная способность Ящеров", "сода"):
        assert detector.detect(text) is None, text


def test_upgrades_and_town_levels_are_read_off_the_creature_cards():
    from h3rag.retrieve.entities import TierTable
    names = {"creature:medusa": "Медуза", "creature:medusa-queen": "Медуза-королева", "creature:pirate": "Пират",
             "creature:corsair": "Корсар", "creature:sea-dog": "Морской волк", "creature:couatl": "Коатль",
             "creature:crimson-couatl": "Багровый коатль", "creature:dreadnought": "Дредноут",
             "creature:juggernaut": "Джаггернаут"}

    def card(entity, town, level, gold):
        return {"entity": entity, "text": f"FizMiG › III АРМИЯ › 3.1 Существа › Существа {town}: Существо: "
                                          f"{names[entity]}; Ур: {level}; Атака: 9; Золото: {gold}; Ресурсы: -"}

    cards = [card("creature:medusa", "Темницы", 4, 300), card("creature:medusa-queen", "Темницы", 4, 330),
             card("creature:pirate", "Причала [HotA]", 3, 225), card("creature:corsair", "Причала [HotA]", 3, 275),
             card("creature:sea-dog", "Причала [HotA]", 3, 375), card("creature:couatl", "Фабрики [HotA]", 7, 2000),
             card("creature:dreadnought", "Фабрики [HotA]", 7, 2200),
             card("creature:crimson-couatl", "Фабрики [HotA]", 7, 3500),
             card("creature:juggernaut", "Фабрики [HotA]", 7, 3500)]
    towns = {"town:dungeon": "Темница", "town:cove": "Причал", "town:factory": "Фабрика"}
    tiers = TierTable(cards, towns, names)
    assert tiers.upgrades("creature:medusa") == ["creature:medusa-queen"]
    assert tiers.upgrades("creature:pirate") == ["creature:corsair", "creature:sea-dog"]  # two upgrades
    assert tiers.upgrades("creature:couatl") == ["creature:crimson-couatl"]  # the upgrade holding its name
    assert tiers.upgrades("creature:dreadnought") == ["creature:juggernaut"]  # the one holding no other's name
    assert tiers.resolve("сколько стоит апнутая медуза", ["creature:medusa"]) == ["creature:medusa-queen"]
    assert tiers.resolve("т4 темницы сколько хп", []) == ["creature:medusa", "creature:medusa-queen"]
    assert tiers.resolve("сколько стоит медуза", ["creature:medusa"]) == []  # no upgrade word, no level


@needs_spacy
def test_slang_that_reads_alike_names_all_its_entities():
    m = EntityMatcher(ENTITIES + [{"id": "town:necropolis", "type": "town", "name": "Некрополис", "en": "Necropolis",
                                   "aliases": []},
                                  {"id": "skill:necromancy", "type": "skill", "name": "Некромантия",
                                   "en": "Necromancy", "aliases": []}],
                      TYPES | {"town"}, slang=[{"alias": "некра", "ids": ["skill:necromancy"]},
                                               {"alias": "некр", "ids": ["town:necropolis"]}])
    assert set(m.find("что дает некра")) == {"skill:necromancy", "town:necropolis"}  # both read "некр"


def test_a_level_is_a_player_tier_not_a_dwelling_level():
    from h3rag.retrieve.entities import TierTable
    names = {"creature:medusa": "Медуза", "creature:medusa-queen": "Медуза-королева"}
    cards = [{"entity": e, "text": f"› Существа Темницы: Существо: {names[e]}; Ур: 4; Золото: {g};"}
             for e, g in (("creature:medusa", 300), ("creature:medusa-queen", 330))]
    tiers = TierTable(cards, {"town:dungeon": "Темница"}, names)
    assert tiers.resolve("тир 4 темницы", []) == ["creature:medusa", "creature:medusa-queen"]
    assert tiers.resolve("сколько стоит жилище 4 уровня в темнице", []) == []  # a dwelling's level


@needs_spacy
def test_the_rewrite_can_name_every_entity_it_found(matcher):
    canon = CanonicalQuery(Echo(), matcher, mode="all")
    canon.retrieve("кто быстрее фегикс или архангел")
    assert canon.retriever.queries[-1] == "кто быстрее фегикс или архангел (Феникс; Архангел)"
    canon.retrieve("кто быстрее феникс или архангел")
    assert canon.retriever.queries[-1] == "кто быстрее феникс или архангел"  # nothing to add: as it was


def test_a_creature_card_the_tier_table_cannot_read_is_an_error_not_a_smaller_table():
    import pytest
    from h3rag.retrieve.entities import TierTable
    names = {"creature:medusa": "Медуза", "creature:troll": "Тролль"}
    towns = {"town:dungeon": "Темница"}

    def card(entity, place, row):
        return {"entity": entity, "text": f"FizMiG › III АРМИЯ › 3.1 Существа › {place}: {row}"}

    medusa = card("creature:medusa", "Существа Темницы", "Существо: Медуза; Ур: 4; Атака: 9; Золото: 300")
    troll = card("creature:troll", "Нейтральные существа", "Существо: Тролль; Ур: 5; Атака: 14; Золото: 500")
    assert set(TierTable([medusa, troll], towns, names).place) == {"creature:medusa"}  # a neutral one has no town
    for broken in (card("creature:medusa", "Существа Темницы", "Существо: Медуза; Ур: 4; Атака: 9; Цена: 300"),
                   card("creature:medusa", "Существа Болота", "Существо: Медуза; Ур: 4; Атака: 9; Золото: 300")):
        with pytest.raises(ValueError, match="creature:medusa"):  # the row written another way; an unknown town
            TierTable([broken, troll], towns, names)
