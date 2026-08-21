"""Lexical analysis for BM25: text -> terms -> sparse vectors.

Russian needs the forms of a word to meet: "Полуросликов" in a question and
"Полурослик" in a table. Three analyzers do it differently (English words always
go through the English Snowball stemmer, numbers stay as they are, stop words
are dropped):

- snowball  rule-based suffix stripping: any string, no dictionary, no context.
            Crude: "маг" and "магия" meet, "огонь" and "огня" do not.
- spacy     lemmas of the spaCy pipeline ru_core_news_sm (pymorphy3 inside,
            the part of speech from its tagger). A word missing from the
            dictionary keeps its surface form: "полуросликов" stays as it is.
- morph     the pymorphy3 lemma of the most likely parse when the word is in
            its dictionary, the Snowball stem otherwise; no context.

BM25 in two halves: a document vector holds the saturated term frequency
tf·(k1+1) / (tf + k1·(1 − b + b·len/avg_len)), a query vector holds 1 per
term, and Qdrant multiplies by the term's IDF (Modifier.IDF), so the dot
product is the BM25 score. Terms become vector indices through a 32-bit hash:
no vocabulary to keep next to the index.
"""
import hashlib
import re
from collections import Counter
from functools import lru_cache

WORD = re.compile(r"[a-zа-яё0-9]+")
CYRILLIC = re.compile(r"[а-яё]")
LATIN = re.compile(r"[a-z]")


@lru_cache(maxsize=1)
def stop_words():
    from spacy.lang.en.stop_words import STOP_WORDS as EN
    from spacy.lang.ru.stop_words import STOP_WORDS as RU
    return frozenset(w.replace("ё", "е") for w in RU | EN)


@lru_cache(maxsize=2)
def _snowball(language):
    import snowballstemmer
    return snowballstemmer.stemmer(language)


def _final(term):
    return term.replace("ё", "е")


class SnowballAnalyzer:
    name = "snowball"

    def _term(self, word):
        if CYRILLIC.search(word):
            return _snowball("russian").stemWord(word)
        if LATIN.search(word):
            return _snowball("english").stemWord(word)
        return word

    def terms(self, text):
        words = WORD.findall(text.lower().replace("ё", "е"))
        return [_final(self._term(w)) for w in words if w not in stop_words()]

    def terms_many(self, texts):
        return [self.terms(t) for t in texts]


class MorphAnalyzer(SnowballAnalyzer):
    name = "morph"

    def __init__(self):
        import pymorphy3
        self.morph = pymorphy3.MorphAnalyzer()
        self.cache = {}

    def _term(self, word):
        if not CYRILLIC.search(word):
            return super()._term(word)
        if word not in self.cache:
            parse = self.morph.parse(word)[0]
            self.cache[word] = parse.normal_form if parse.is_known else _snowball("russian").stemWord(word)
        return self.cache[word]


@lru_cache(maxsize=1)
def shared_morph():
    """One MorphAnalyzer for the process: pymorphy3 loads its dictionaries once, and the corpus vocabulary, the
    entity patterns and the questions share one lemma cache. The analyzer is deterministic, so whoever asked
    about a word first changes no term."""
    return MorphAnalyzer()


class SpacyAnalyzer:
    name = "spacy"

    def __init__(self, model="ru_core_news_sm", batch_size=64):
        import spacy
        self.nlp = spacy.load(model, exclude=["parser", "ner", "senter"])
        self.batch_size = batch_size

    def _doc_terms(self, doc):
        out = []
        for token in doc:
            word = token.text.lower().replace("ё", "е")
            if not WORD.fullmatch(word):
                out += SnowballAnalyzer().terms(word)  # "СМ*10" kept whole by spaCy: its words, as Snowball sees them
                continue
            if word in stop_words():
                continue
            if CYRILLIC.search(word):
                out.append(_final(token.lemma_.lower()))
            elif LATIN.search(word):
                out.append(_final(_snowball("english").stemWord(word)))
            else:
                out.append(word)
        return out

    def terms(self, text):
        return self._doc_terms(self.nlp(text))

    def terms_many(self, texts):
        return [self._doc_terms(doc) for doc in self.nlp.pipe(texts, batch_size=self.batch_size)]


ANALYZERS = {"snowball": SnowballAnalyzer, "morph": MorphAnalyzer, "spacy": SpacyAnalyzer}


def make_analyzer(name):
    if name not in ANALYZERS:
        raise SystemExit(f"unknown analyzer {name!r}; known: {', '.join(ANALYZERS)}")
    return ANALYZERS[name]()


def term_id(term):
    """A stable 32-bit index for a term (Qdrant sparse indices are u32)."""
    return int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "little")


def _sparse(weights):
    by_id = Counter()
    for term, w in weights.items():
        by_id[term_id(term)] += w  # a hash collision adds up, it never drops a term
    ids = sorted(by_id)
    return ids, [float(by_id[i]) for i in ids]


class BM25:
    """The document half of BM25 (term frequency saturation, length normalization)."""

    def __init__(self, k1=1.2, b=0.75, avg_len=None):
        self.k1, self.b, self.avg_len = k1, b, avg_len

    def fit(self, docs_terms):
        self.avg_len = sum(len(t) for t in docs_terms) / max(len(docs_terms), 1)
        return self

    def doc_vector(self, terms):
        tf, norm = Counter(terms), self.k1 * (1 - self.b + self.b * len(terms) / self.avg_len)
        return _sparse({t: f * (self.k1 + 1) / (f + norm) for t, f in tf.items()})


def query_vector(terms):
    """1 per distinct query term: Qdrant's IDF modifier turns the dot product into BM25."""
    return _sparse({t: 1.0 for t in set(terms)})
