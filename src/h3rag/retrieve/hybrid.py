"""Hybrid retrieval: several ranked lists fused by reciprocal rank fusion.

RRF looks at ranks only, not at scores: a cosine similarity of 0.6 and a BM25
score of 14 cannot be added, but "3rd here, 1st there" can. A chunk scores
Σ w_i / (k + rank_i) over the lists it appears in (ranks from 1); k = 60 keeps
a single first place from outweighing agreement between the lists. Qdrant's own
fusion is used only as a test oracle (tests/test_hybrid.py); it counts ranks
from 0, so its k = 61 is the k = 60 here.
"""
from collections import defaultdict


def rrf(rankings, k=60, weights=None):
    """[(id, score), ...] best first. Ties go to the id that appears earlier in a list."""
    scores, first_seen = defaultdict(float), {}
    for i, ranking in enumerate(rankings):
        weight = weights[i] if weights else 1.0
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] += weight / (k + rank)
            first_seen.setdefault(doc_id, (rank, i))
    return sorted(scores.items(), key=lambda x: (-x[1], first_seen[x[0]]))


def query_language(text):
    """ru when the query has any Cyrillic letter, else en.

    A Russian question names games and items in Latin ("Кто написал музыку к
    Heroes of Might and Magic III?" has more Latin letters than Cyrillic), an
    English one never writes Cyrillic: counting letters made such Russian
    questions English.
    """
    return "ru" if any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in text) else "en"


class HybridRetriever:
    """Runs every retriever (each brings its own candidates) and fuses their rankings.

    `langs` (optional, one per retriever) limits a retriever to queries in those
    languages: lexical matching needs the language of the corpus, and an English
    question to a mostly Russian corpus gets a BM25 list of noise.
    """

    def __init__(self, retrievers, k, top_k, weights=None, langs=None):
        self.retrievers = retrievers
        self.k = k
        self.top_k = top_k
        self.weights = weights
        self.langs = langs
        self.kind = "hybrid:" + "+".join(r.kind + (f"[{','.join(langs[i])}]" if langs and langs[i] else "")
                                         for i, r in enumerate(retrievers))
        self.collections = [c for r in retrievers for c in r.collections]

    def retrieve(self, query, where=None):
        """where: a Qdrant filter on the payload that every retriever applies (None: none)."""
        lang = query_language(query)
        use = [i for i in range(len(self.retrievers)) if not self.langs or not self.langs[i] or lang in self.langs[i]]
        if len(use) == 1 and not hasattr(self.retrievers[use[0]], "retrieve_lists"):
            return self.retrievers[use[0]].retrieve(query, where)[:self.top_k]
        lists, weights = [], []
        for i in use:  # a retriever with retrieve_lists brings several lists (one per entity of the question)
            r = self.retrievers[i]
            got = r.retrieve_lists(query, where) if hasattr(r, "retrieve_lists") else [r.retrieve(query, where)]
            lists += got
            weights += [self.weights[i] if self.weights else 1.0] * len(got)
        payloads = {}
        for hits in lists:
            for _, payload in hits:
                payloads.setdefault(payload["chunk_id"], payload)
        fused = rrf([[payload["chunk_id"] for _, payload in hits] for hits in lists], self.k, weights)
        return [(score, payloads[chunk_id]) for chunk_id, score in fused[:self.top_k]]
