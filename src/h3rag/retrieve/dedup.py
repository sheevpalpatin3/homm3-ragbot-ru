"""A source that mostly repeats one already taken gives its place to the next candidate.

The reranker orders sources by relevance alone: a card and the paragraph it was
built from, or two windows of one table, both score high and take two of the
five places of the context with the same text. Here the first `window` places
are taken greedily down the ranking: a candidate whose word 5-grams are at least
`threshold` inside one source already taken is passed over, and the next
candidate takes its place; the passed-over ones follow the taken ones, in their
order. Text only: nothing here knows the game.
"""
import re
import time

WORD = re.compile(r"\w+")


def shingles(text, n=5):
    """The word n-grams of a text, lower-cased (a text shorter than n words is one n-gram)."""
    words = WORD.findall(text.lower())
    return {tuple(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def contained(a, b):
    """The share of the shingles of a that are also in b."""
    return len(a & b) / max(1, len(a))


class Taken:
    """The texts taken so far, as shingles: the one step of every dedup here (dedup below, the agent's searches)."""

    def __init__(self, threshold, texts=()):
        self.threshold = threshold
        self.seen = [shingles(t) for t in texts]

    def take(self, text):
        """Take a text unless it is at least `threshold` inside one taken before; whether it was taken."""
        s = shingles(text)
        if any(contained(s, t) >= self.threshold for t in self.seen):
            return False
        self.seen.append(s)
        return True


def dedup(hits, window, threshold, text=lambda hit: hit[1]["text"]):
    """hits reordered: the first `window` of them do not repeat one another; the rest keep their order."""
    taken, passed, seen = [], [], Taken(threshold)
    for i, hit in enumerate(hits):
        if len(taken) == window:
            return taken + passed + hits[i:]
        (taken if seen.take(text(hit)) else passed).append(hit)
    return taken + passed


def repeats(texts, threshold):
    """[(i, j)]: the pairs of texts where one is at least `threshold` inside the other (the measure of repeats in a context)."""
    sets = [shingles(t) for t in texts]
    return [(i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))
            if max(contained(sets[i], sets[j]), contained(sets[j], sets[i])) >= threshold]


class DedupRetriever:
    """A retriever whose first `window` hits do not repeat one another (see dedup).

    The inner retriever has to bring more than `window` hits for a passed-over
    source to have a replacement: make_retriever asks the reranker for its whole
    head. `last_passed` keeps the chunk ids passed over in the last query.
    """

    def __init__(self, retriever, threshold, window, top_k):
        self.retriever = retriever
        self.threshold = threshold
        self.window = window
        self.top_k = top_k
        self.kind = f"{retriever.kind}>dedup:{threshold:g}@{window}"
        self.collections = retriever.collections
        self.last_ms = None
        self.last_passed = None

    def retrieve(self, query, **options):
        hits = self.retriever.retrieve(query, **options)
        started = time.perf_counter()
        out = dedup(hits, self.window, self.threshold)
        head = {id(h) for h in out[:self.window]}
        self.last_passed = [h[1]["chunk_id"] for h in hits[:self.window] if id(h) not in head]
        self.last_ms = {**(getattr(self.retriever, "last_ms", None) or {}),
                        "dedup": (time.perf_counter() - started) * 1000}
        return out[:self.top_k]
