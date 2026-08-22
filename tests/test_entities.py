import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from h3rag.retrieve.entities import EntityMatcher, EntityRetriever, common_terms

ENTITIES = [
    {"id": "creature:halfling", "type": "creature", "name": "Полурослик", "en": "Halfling", "aliases": ["Хоббит"]},
    {"id": "creature:mage", "type": "creature", "name": "Маг", "en": "Mage", "aliases": []},
    {"id": "spell:haste", "type": "spell", "name": "Ускорение", "en": "Haste", "aliases": ["Скорость", "Спешка"]},
    {"id": "skill:sorcery", "type": "skill", "name": "Волшебство", "en": "Sorcery", "aliases": ["Магия"]},
    {"id": "interface:attack", "type": "interface", "name": "Атака", "en": "Attack", "aliases": []},
]
needs_spacy = pytest.mark.skipif(not importlib.util.find_spec("spacy"), reason="spaCy not installed")


def test_common_terms_are_the_frequent_ones():
    assert common_terms(["маг и огонь", "огонь", "огня много"], share=0.5) == {"огонь"}


@needs_spacy
def test_entity_matcher_meets_word_forms_and_skips_common_aliases():
    m = EntityMatcher(ENTITIES, {"creature", "spell", "skill"}, common={"скорость", "магия"})
    assert m.find("Какая скорость у Полуросликов?") == ["creature:halfling"]  # "скорость" is a word, not Haste
    assert m.find("Что делает заклинание Спешка?") == ["spell:haste"]  # a rare old name still counts
    assert m.find("Как работает Магия огня?") == []  # the lemma keeps "магия" apart from "Маг"
    assert m.find("Who is faster, a Mage or a Halfling?") == ["creature:mage", "creature:halfling"]
    assert m.find("Какая Атака у Мага?") == ["creature:mage"]  # interface terms are not matched


class FakeClient:
    def query_points(self, collection_name, query, using, limit, with_payload, query_filter):
        entity = query_filter.must[0].match.value
        return SimpleNamespace(points=[SimpleNamespace(score=0.9, payload={"chunk_id": f"card:{entity}"})])


class FakeMatcher:
    def find(self, text):
        return ["creature:monk", "creature:mage"]


def test_entity_retriever_brings_a_list_per_entity():
    dense = SimpleNamespace(vector=lambda q: np.zeros(4), store=SimpleNamespace(client=FakeClient()), collection="c")
    lists = EntityRetriever(FakeMatcher(), dense, k=5).retrieve_lists("Кто дороже: Монах или Маг?")
    assert [[p["chunk_id"] for _, p in hits] for hits in lists] == [["card:creature:monk"], ["card:creature:mage"]]
