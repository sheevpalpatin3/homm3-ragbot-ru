"""Versions in retrieval: which version a question asks about, a filter to it, a boost of its own chunks.

Every chunk lists in its payload the versions it describes (`versions`): most
text is common to all of them, some is specific to one. A question about one
version should not get the rules of another, so:
- the filter keeps the chunks whose versions include the asked one (Qdrant
  MatchAny over the array): common chunks stay, the other version's go;
- the boost settles a conflict between a common chunk and a specific one. They
  may state different rules for the same thing (FizMiG writes the HotA rule in
  the main text and the SoD difference in a green box), and the specific one
  wins: after the fusion and before the reranker, a chunk specific to the asked
  version has its reciprocal rank 1 / (k + rank) multiplied by 1 + boost. With
  k = 60, boost 0.05 lifts it about three places (5th to 2nd, 10th to 7th):
  a nudge between near neighbours, not a jump over the whole list.

Which version: the caller's (an API parameter), else the one the question
names ("в HotA", "in SoD"); a question naming none, or two, gets neither the
filter nor the boost. The version names and their patterns are configuration
(configs/retrieval.yaml), not code.
"""
import re

from qdrant_client import models

ANY = "any"  # the caller asks for no version: no detection, no filter


class VersionDetector:
    """The one version a text names, by regular expressions per version."""

    def __init__(self, patterns):
        self.patterns = {version: re.compile("|".join(p), re.IGNORECASE) for version, p in patterns.items()}

    def detect(self, text):
        found = [version for version, rx in self.patterns.items() if rx.search(text or "")]
        return found[0] if len(found) == 1 else None


def version_filter(version, field="versions"):
    """A Qdrant filter: the chunk's `field` array holds the version."""
    return models.Filter(must=[models.FieldCondition(key=field, match=models.MatchAny(any=[version]))])


class VersionedRetriever:
    """A retriever that resolves the version of a query, filters to it and boosts the chunks specific to it.

    retrieve(query, version=None): version None — detect it (when a detector is
    set); ANY — no version. The inner retriever gets the filter as `where`.
    `last_version` is the version the last query was served with.
    """

    def __init__(self, retriever, detector=None, filter=True, boost=0.0, k=60, field="versions"):
        self.retriever = retriever
        self.detector = detector
        self.filter = filter
        self.boost = boost
        self.k = k
        self.field = field
        parts = [name for name, on in (("detect", detector), ("filter", filter), (f"boost:{boost:g}", boost)) if on]
        self.kind = f"{retriever.kind}>versions:{'+'.join(parts)}" if parts else retriever.kind
        self.collections = retriever.collections
        self.last_version = None

    def resolve(self, query, version=None):
        if version == ANY:
            return None
        return version or (self.detector.detect(query) if self.detector else None)

    def retrieve(self, query, version=None):
        version = self.last_version = self.resolve(query, version)
        if not version or not (self.filter or self.boost):
            return self.retriever.retrieve(query)
        hits = self.retriever.retrieve(query, where=version_filter(version, self.field)) if self.filter \
            else self.retriever.retrieve(query)
        if not self.boost:
            return hits
        scored = [((1.0 + self.boost * (list(payload.get(self.field) or []) == [version])) / (self.k + rank), payload)
                  for rank, (_, payload) in enumerate(hits, 1)]
        return sorted(scored, key=lambda hit: -hit[0])  # stable: a tie keeps the order
