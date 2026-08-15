"""Repairing words that narrow PDF cells broke apart, using the book's own vocabulary.

Two kinds of damage:
- a word split by a line break without a hyphen ("Преисподня" + "я" in the
  glossary): glue_broken_words();
- a word split by the author's hyphen ("Заклинатель-" + "ница" in a creature
  table): unhyphenate(). Real compounds ("Медуза-королева", "Олгой-хорхой")
  must survive, so a hyphen is removed only when the solid word occurs in the book.
"""
import re

SHORT_EN_WORDS = {"of", "a", "an", "to", "in", "on", "the", "and", "or", "de", "la", "le"}
# A left part with a typical full-word ending is a whole word, not a fragment ("Небесное око").
WORD_ENDINGS = ("ое", "ый", "ий", "ой", "ая", "яя", "ые", "ие", "ей", "ом", "ем", "ам", "ям",
                "ах", "ях", "ов", "ев", "ть", "ия", "ца")
SHORT_RU_WORDS = {
    "и", "а", "в", "к", "с", "у", "о", "я", "на", "по", "за", "из", "от", "до", "не", "ни", "но",
    "же", "ли", "бы", "что", "как", "так", "для", "при", "про", "без", "над", "под", "это",
    "его", "её", "ее", "их", "все", "всё", "он", "она", "оно", "они", "мы", "вы", "ты", "да",
    "нет", "или", "уже", "ещё", "еще", "тот", "там", "тут", "где", "кто", "чем", "раз", "два",
    "три", "ур", "лет", "год", "дом", "зал", "лес", "бой", "маг", "мир", "сын", "ход",
}
WORD = re.compile(r"[A-Za-zА-Яа-яЁё]+")
HYPHENATED = re.compile(r"\b([А-Яа-яЁё]+)-([а-яё]+)\b")


def _key(word):
    return word.lower().replace("ё", "е")


def vocabulary(texts):
    vocab = set()
    for t in texts:
        vocab.update(_key(w) for w in WORD.findall(t))
    return vocab


def glue_broken_words(text, vocab):
    """'Забывчивос ть' -> 'Забывчивость': glue a fragment back when the sum is a word.

    Glue if the left part is not a word on its own, or if the right part is a
    short tail ending the cell ('артефактам и' -> 'артефактами': both halves are
    real words, but a cell does not end with the conjunction 'и').
    """
    tokens = text.split(" ")
    out, glued_last = [], False
    for k, tok in enumerate(tokens):
        if out and tok[:1].islower() and not glued_last:
            left = out[-1]
            lw = _key(left).strip(".,;:()")
            rw = _key(tok).strip(".,;:()")
            joined = lw + rw
            cyrillic = bool(re.search(r"[а-я]", joined))
            short_tail = len(rw) <= 3 and k == len(tokens) - 1
            bare_suffix = (rw.isalpha() and len(rw) <= 3 and rw not in SHORT_RU_WORDS
                           and lw not in vocab and left[-1:].isalpha() and not lw.endswith(WORD_ENDINGS))
            if cyrillic and (joined in vocab and (lw not in vocab or short_tail) or bare_suffix):
                out[-1] = left + tok  # "Деревенски й": a bare suffix is never a word
                glued_last = True
                continue
            if not cyrillic and len(rw) <= 2 and rw not in SHORT_EN_WORDS and left[-1:].isalpha():
                out[-1] = left + tok  # "Forgetfulnes s"
                glued_last = True
                continue
        out.append(tok)
        glued_last = False
    return " ".join(out)


def unhyphenate(text, vocab):
    """'Заклинатель-ница' -> 'Заклинательница' if the solid word occurs in the book."""
    def fix(m):
        solid = m.group(1) + m.group(2)
        return solid if _key(solid) in vocab else m.group(0)
    return HYPHENATED.sub(fix, text)
