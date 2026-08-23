"""Player names in a question: the reviewed slang and the query rewrite.

configs/slang.yaml is written from a player's review (scripts/apply_review.py):
    entities: [{alias: арх, names: [Архангел]}, ...]     # official names of the registry
    terms: [{slang: хп, means: здоровье}, ...]           # game words the corpus writes out

The matcher takes the entity aliases as patterns (entities.py). The rewrite
adds, in parentheses, the canonical names of the entities that slang, a typo or
an ellipsis named, and the meanings of term slang, so dense search, BM25 and the
reranker read "Архангел" where the player wrote "арх":
    "кто ходит раньше феникс или арх" -> "кто ходит раньше феникс или арх (Архангел)"
A question named by the registry's own names is left as it is. The model still
gets the question as it was asked.
"""
from collections import defaultdict

from h3rag.config import load_config
from h3rag.retrieve.entities import _norm_text
from h3rag.retrieve.hybrid import query_language
from h3rag.retrieve.lexical import shared_morph

ADDED = ("slang", "typo", "ellipsis", "upgrade")  # how an entity was named for its canonical name to be added


def load_slang(path, entities):
    """The reviewed slang, registry names resolved to ids: ([{"alias", "ids"}], [{"slang", "means"}])."""
    cfg = load_config(path) or {}
    by_name = defaultdict(set)
    for e in entities:
        by_name[_norm_text(e["name"])].add(e["id"])
    aliases, unknown = [], set()
    for item in cfg.get("entities") or []:
        ids = set()
        for name in item.get("names") or []:
            if _norm_text(name) in by_name:
                ids |= by_name[_norm_text(name)]
            else:
                unknown.add(name)
        if ids:
            aliases.append({"alias": str(item["alias"]), "ids": sorted(ids)})
    if unknown:
        raise SystemExit(f"{path}: names that are not in the registry: {', '.join(sorted(unknown))}")
    return aliases, [{"slang": str(t["slang"]), "means": str(t["means"])} for t in cfg.get("terms") or []]


class TermSlang:
    """Game words players shorten ("хп" — здоровье): the meanings of the slang words of a text.

    One-word slang only. A slang word that is a common word of the corpus, or a
    name of the registry, is left out: it would fire on ordinary questions.
    """

    def __init__(self, terms, common=frozenset(), taken=frozenset()):
        self.analyzer = shared_morph()
        self.meanings = {}
        for t in terms:
            words = self.analyzer.terms(t["slang"])
            if len(words) == 1 and words[0] not in common and _norm_text(t["slang"]) not in taken:
                self.meanings.setdefault(words[0], t["means"])

    def meanings_of(self, text):
        out = []
        for term in self.analyzer.terms(text):
            meaning = self.meanings.get(term)
            if meaning and meaning not in out:
                out.append(meaning)
        return out


class CanonicalQuery:
    """A retriever behind the query rewrite: canonical names for slang, typos and ellipses, meanings of term slang.

    `last_analysis` keeps what the last query was understood as: {"entities",
    "named", "added", "query"} (the service writes it to its journal).
    """

    def __init__(self, retriever, matcher, terms=None, mode="added"):
        """mode: "added" writes the names slang, a typo, an ellipsis or an upgrade gave; "all" then writes the names
        of every entity found, so the one the rewrite named does not outweigh the ones the player named right."""
        self.retriever = retriever
        self.matcher = matcher
        self.terms = terms
        self.mode = mode
        parts = [name for name, on in (("slang", matcher.slang_ids or terms), ("typos", matcher.fuzzy),
                                       ("ellipsis", matcher.ellipsis), ("tiers", matcher.tiers)) if on]
        self.kind = f"query:{'+'.join(parts) or 'names'}{':all' if mode == 'all' else ''}>{retriever.kind}"
        self.collections = retriever.collections
        self.last_analysis = None

    @property
    def last_ms(self):
        return getattr(self.retriever, "last_ms", None)

    def rewrite(self, query):
        analysis = self.matcher.analyze(query)
        english = query_language(query) == "en"  # an English question gets English names and stays English
        names = self.matcher.en_names if english else self.matcher.names
        added = [names[i] for i in analysis["ids"] if analysis["named"][i] in ADDED]
        if added and self.mode == "all":
            added = [names[i] for i in analysis["ids"]]
        if self.terms and not english:
            added += [m for m in self.terms.meanings_of(query) if m not in added]
        rewritten = f"{query} ({'; '.join(added)})" if added else query
        self.last_analysis = {"entities": analysis["ids"], "named": analysis["named"], "added": added,
                              "query": rewritten}
        return rewritten

    def retrieve(self, query, **options):
        return self.retriever.retrieve(self.rewrite(query), **options)
