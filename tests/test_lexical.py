import importlib.util

import pytest

from h3rag.retrieve.lexical import (BM25, MorphAnalyzer, SnowballAnalyzer, make_analyzer, query_vector, shared_morph,
                                   term_id)


def test_snowball_meets_word_forms_and_drops_stop_words():
    a = SnowballAnalyzer()
    assert a.terms("Какая скорость у Полуросликов?") == ["скорост", "полурослик"]
    assert a.terms("Полурослик") == ["полурослик"]
    assert a.terms("маг магия") == ["маг", "маг"]  # crude: two different words meet
    assert a.terms("огонь огня") == ["огон", "огн"]  # and two forms of one word do not
    assert a.terms("Haspid speeds 3000 Ёж") == ["haspid", "speed", "3000", "еж"]


def test_morph_takes_dictionary_lemmas_and_stems_the_rest():
    a = MorphAnalyzer()
    assert a.terms("маг магия огонь огня") == ["маг", "магия", "огонь", "огонь"]
    assert a.terms("Полуросликов") == ["полурослик"]  # not in the dictionary: the Snowball stem


def test_the_entity_matcher_and_the_slang_share_one_morph_analyzer():
    from h3rag.retrieve.slang import TermSlang
    shared = shared_morph()
    assert shared_morph() is shared and isinstance(shared, MorphAnalyzer)
    assert TermSlang([{"slang": "хп", "means": "здоровье"}]).analyzer is shared
    assert shared.terms("Полуросликов") == MorphAnalyzer().terms("Полуросликов")  # its cache changes no term


@pytest.mark.skipif(not importlib.util.find_spec("ru_core_news_sm"), reason="spaCy model not installed")
def test_spacy_keeps_a_word_it_does_not_know_as_it_is():
    a = make_analyzer("spacy")
    assert a.terms("Какая скорость у Полуросликов?") == ["скорость", "полуросликов"]
    assert a.terms_many(["огонь", "огня"]) == [["огонь"], ["огонь"]]


def test_bm25_document_weights_saturate_and_follow_length():
    bm25 = BM25(k1=1.2, b=0.75, avg_len=4)
    weights = dict(zip(*bm25.doc_vector(["a", "a", "b", "c"])))  # average length: the norm is k1
    assert weights[term_id("a")] == pytest.approx(2 * 2.2 / (2 + 1.2))
    assert weights[term_id("b")] == pytest.approx(2.2 / (1 + 1.2))
    longer = dict(zip(*bm25.doc_vector(["b"] + ["x"] * 7)))
    assert longer[term_id("b")] < weights[term_id("b")]  # the same term counts less in a longer text
    ids, values = query_vector(["a", "b", "a"])
    assert set(ids) == {term_id("a"), term_id("b")} and values == [1.0, 1.0]
    assert BM25().fit([["a"], ["a", "b", "c"]]).avg_len == 2
