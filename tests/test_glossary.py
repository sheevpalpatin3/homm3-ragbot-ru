import pytest

from h3rag.normalize.fizmig_glossary import split_variants
from h3rag.normalize.words import glue_broken_words, unhyphenate, vocabulary

VOCAB = vocabulary([
    "Преисподняя Подземелье артефактами артефактам Кольцо мороза небесное око "
    "Огненный столп Город мёртвых и замок башня"
])


@pytest.mark.parametrize("broken, fixed", [
    ("Преисподня я", "Преисподняя"),          # left part is not a word, the sum is
    ("Подземель е", "Подземелье"),
    ("Торговцы артефактам и", "Торговцы артефактами"),  # short tail ending the cell
    ("Деревенски й холл", "Деревенский холл"),  # bare suffix, sum unknown to the book
    ("Тренировоч ный лагерь", "Тренировочный лагерь"),
    ("Forgetfulnes s", "Forgetfulness"),
])
def test_broken_words_are_glued(broken, fixed):
    assert glue_broken_words(broken, VOCAB) == fixed


@pytest.mark.parametrize("text", [
    "Кольцо мороза", "Небесное око", "Огненный столп", "Замок и башня", "Pillar of Fire", "Город мёртвых",
])
def test_real_word_pairs_are_kept(text):
    assert glue_broken_words(text, VOCAB) == text


def test_variants_split_on_slash_and_rename_arrow():
    assert split_variants("Караулка -> / Сторожевая") == ["Караулка", "", "Сторожевая"]
    assert [v for v in split_variants("Погребальный костёр - > Похоронный костёр") if v] == [
        "Погребальный костёр", "Похоронный костёр"]


def test_author_hyphen_is_removed_only_for_known_solid_words():
    vocab = vocabulary(["Заклинательница и могущественный лич"])
    assert unhyphenate("Заклинатель-ница", vocab) == "Заклинательница"
    assert unhyphenate("Могуществен-ный лич", vocab) == "Могущественный лич"
    assert unhyphenate("Медуза-королева", vocab) == "Медуза-королева"  # a real compound
    assert unhyphenate("Олгой-хорхой", vocab) == "Олгой-хорхой"
