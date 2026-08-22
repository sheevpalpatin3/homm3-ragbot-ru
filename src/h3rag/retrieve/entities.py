"""Entities named in a question, and a ranked list of each one's own chunks for the fusion.

The matcher is a spaCy pipeline: the tokenizer, a component that sets every
token's NORM to its morph term (the pymorphy3 lemma, the Snowball stem for a word
the dictionary does not know), and an EntityRuler over the entity registry that
matches on NORM. So "Полуросликов" meets the pattern "Полурослик" (no lemma for
an unknown word, the stem does it), and "магия" does not meet "Маг" (the stem
would glue them, the lemma keeps them apart). A name that several entities
share counts only for the entity whose own name it is.

A question that names two creatures ("Кто дороже: Монах или Маг?") gets one
list per creature (its card, its links), so neither drowns the other.

How players write; each part is optional:
- slang: reviewed player names ("арх", "вампы") are patterns too, and a name
  of several entities (a creature and its upgrade) names all of them;
- inflection: a word pymorphy does not know is stemmed, and the stemmer cuts
  some unevenly ("голем" to "гол", "голема" to "голем"), so such a name also
  gets a pattern in an oblique case;
- typos: an unknown word (no term of the corpus) whose Snowball stem is one or
  two edits from the stem of a word of a name is read as that word, unless an
  ordinary word of the corpus is as close (FuzzyNames);
- ellipsis: "красный или зелёный дракон" names both dragons;
- a one-word hero name right after an adjective ("Кристаллического дракона")
  is a word of a longer name the registry lacks, not the hero (Дракон).
`analyze(text)` also says how each entity was named: the query rewrite
(retrieve/slang.py) adds the canonical names of what slang, a typo or an
ellipsis named.
"""
import re
from collections import Counter, defaultdict

import numpy as np
from qdrant_client import models

from h3rag.retrieve.lexical import CYRILLIC, WORD, _snowball, shared_morph

PATTERN_LABEL = "ENTITY"
GROUP = "group:"              # the id of a pattern that names several entities
ADJECTIVES = {"ADJF", "ADJS", "PRTF"}
CONJUNCTIONS = {"или", "и", "or", "and", ","}


def _norm_text(text):
    return re.sub(r"\s+", " ", (text or "").lower().replace("ё", "е")).strip()


def stem(word):
    """The Russian Snowball stem: what typo tolerance compares (a misspelt word has no lemma)."""
    return _snowball("russian").stemWord(word.lower().replace("ё", "е")).replace("ё", "е")


def register_morph_norms():
    """The spaCy component "morph_norms": NORM = the morph term of a word (registered once per process)."""
    from spacy.language import Language
    if Language.has_factory("morph_norms"):
        return
    analyzer = shared_morph()

    @Language.component("morph_norms")
    def morph_norms(doc):
        for token in doc:
            if token.is_alpha:
                token.norm_ = analyzer._term(token.lower_.replace("ё", "е"))
        return doc


def corpus_vocabulary(texts):
    """One pass over the corpus: the document frequency of every morph term, and every word (lowercase, е for ё)."""
    analyzer, df, words = shared_morph(), Counter(), set()
    for text in texts:
        df.update(set(analyzer.terms(text)))
        words.update(w for w in WORD.findall(text.lower().replace("ё", "е")) if CYRILLIC.search(w))
    return df, words


def common_terms(texts, share, df=None):
    """Morph terms found in more than `share` of the texts: ordinary words, not names."""
    df = df if df is not None else corpus_vocabulary(texts)[0]
    return {term for term, n in df.items() if n > share * len(texts)}


def edits(a, b, limit):
    """The edit distance of a and b, a swap of neighbours counting as one edit; limit + 1 once it is past limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], before[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        before, prev = prev, cur
    return prev[-1] if prev[-1] <= limit else limit + 1


ENDINGS = ("а", "у", "ом", "е", "ы", "и", "ов", "ам", "ами", "ах", "ой", "ей", "ю", "я", "ем", "ям", "ями", "ях",
           "ого", "ому", "ым", "ых", "ую", "ая", "ое", "ые", "ий", "ый")


def forms(word):
    """The word and the case forms it may take ("андал" -> "андала", "андалу", ...): rough, but only a target."""
    bases = {word}
    if word[-1] in "аяйоеьыи":
        bases.add(word[:-1])
    if word.endswith(("ий", "ый", "ой", "ая", "ое", "ые")):
        bases.add(word[:-2])
    return {word} | {b + e for b in bases if len(b) >= 3 for e in ENDINGS}


class FuzzyNames:
    """Typo tolerance: an unknown word read as the word of a name one or two edits from one of its case forms.

    name_words: [(word, stem, norm)] of the names, compared in their case forms
    ("Агдала" is one edit from "андала"); terms: the morph terms of the corpus
    (a word the corpus knows is never corrected); corpus_words: the corpus's
    words, of which those that are not forms of a name are ordinary — an
    ordinary word as close as a name wins, so a misspelt "сколько" stays
    itself; limits: [(word length, edits allowed)]. Stems were tried and
    dropped: two stems are close too often ("Сильван" met the hero Сильвия).
    """

    def __init__(self, name_words, terms, corpus_words, limits=((5, 1), (9, 2))):
        self.names = defaultdict(lambda: defaultdict(set))  # (first letter, length) -> {form: norms}
        stems = set()
        for word, s, norm in name_words:
            stems.add(s)
            for f in forms(word):
                self.names[(f[:1], len(f))][f].add(norm)
        self.terms = terms
        self.ordinary = defaultdict(set)  # (first letter, length) -> words that are not forms of a name
        for w in corpus_words:
            if stem(w) not in stems:
                self.ordinary[(w[:1], len(w))].add(w)
        self.limits = sorted((int(n), int(k)) for n, k in limits)
        self.memo = {}

    def limit(self, n):
        return max((k for length, k in self.limits if n >= length), default=0)

    def _near(self, index, word, k):
        """The closest entries of `index` within k edits: (distance, {values})."""
        best, found = k + 1, set()
        for n in range(len(word) - k, len(word) + k + 1):
            for cand, values in index.get((word[:1], n), {}).items():
                d = edits(word, cand, min(k, best))
                if d < best:
                    best, found = d, set(values)
                elif d == best:
                    found |= values
        return best, found

    def correct(self, word, norm):
        """The NORM a misspelt word stands for, or None: a known or short word, nothing close, a tie."""
        word = word.lower().replace("ё", "е")
        if norm in self.terms or not CYRILLIC.search(word):
            return None
        if word not in self.memo:  # a query is read twice (the rewrite, then the entity lists)
            if len(self.memo) > 50_000:
                self.memo.clear()
            self.memo[word] = self._correct(word)
        return self.memo[word]

    def _correct(self, word):
        k = self.limit(len(word))
        if not k:
            return None
        best, found = self._near(self.names, word, k)
        if best > k or len(found) != 1:
            return None
        for n in range(len(word) - best, len(word) + best + 1):
            if any(edits(word, o, best) <= best for o in self.ordinary.get((word[:1], n), ())):
                return None
        return next(iter(found))


UPGRADE_RX = re.compile(r"(?<!\w)(?:апнут\w*|грейд\w*|грейж\w*|улучшенн\w*|ап|т ?2|тир ?2)(?!\w)")
# a level as players write it: "т5", "тир 5", "5 тир"; not "7 уровня", which in a question is a dwelling's
# or a spell's level ("жилище 7 уровня в башне" is no Tower creature)
TIER_RX = re.compile(r"(?<!\w)(?:т|тир) ?([1-7])(?!\w)|(?<!\w)([1-7]) ?тир\w*(?!\w)")
CARD_RX = re.compile(r"› Существа ([^:›|\n]+?): Существо: [^;]+; Ур: (\d+);.*?Золото: (\d+)", re.S)
ROW_RX = re.compile(r": Существо: [^;]+; Ур: \d+;")  # a card that quotes a row of a creature table
# a neutral creature has no town: its row is in "Нейтральные существа", and no level of a town holds it
NEUTRAL_RX = re.compile(r"› Нейтральные существа: Существо: ")


class TierTable:
    """Creatures by town and level, read off the creature cards.

    Players name a creature by its place: "апнутая медуза" is the upgrade of
    Медуза (Медуза-королева), "т5 инферно" the level 5 creatures of Инферно. A
    card says "Существа Темницы: Существо: Медуза; Ур: 4; ... Золото: 300"; at a
    town's level the upgrade costs more. Where a level has more than one line
    (Причал 3, Фабрика 7) an upgrade belongs to the creature whose name it holds
    ("Багровый коатль" to "Коатль"), and one that holds no name belongs to all.
    """

    def __init__(self, cards, towns, names):
        """cards: creature card chunks; towns: {town id: name}; names: {entity id: name}."""
        analyzer = shared_morph()

        def lemma(text):
            return " ".join(analyzer._term(w) for w in WORD.findall(text.lower().replace("ё", "е")))

        town_of = {lemma(name): tid for tid, name in towns.items()}
        self.lemma, self.town_of = lemma, town_of
        self.names = names
        self.towns = set(towns)
        self.at = defaultdict(list)  # (town id, level) -> [(gold, creature id)]
        self.place = {}              # creature id -> (town id, level, gold)
        unread = []
        for card in cards:
            m = CARD_RX.search(card["text"])
            town = town_of.get(lemma(m.group(1).replace("[HotA]", ""))) if m else None
            if town and card.get("entity") in names:
                level, gold = int(m.group(2)), int(m.group(3))
                self.at[(town, level)].append((gold, card["entity"]))
                self.place[card["entity"]] = (town, level, gold)
            elif card.get("entity") in names and ROW_RX.search(card["text"]) and not NEUTRAL_RX.search(card["text"]):
                unread.append(card["entity"])
        if unread:  # the cards are written another way now, or a town is not in the registry: say so, not guess less
            raise ValueError(f"TierTable: no town, level and price read off {len(unread)} creature cards "
                             f"({', '.join(unread[:5])}{', ...' if len(unread) > 5 else ''}): CARD_RX in "
                             "h3rag/retrieve/entities.py reads the row as h3rag/chunk/cards.py writes it")

    def _words(self, creature):
        return [w for w in WORD.findall(self.names[creature].lower().replace("ё", "е")) if len(w) >= 4]

    def upgrades(self, creature):
        """The creatures of the same town and level that cost more and are this one's upgrade."""
        if creature not in self.place:
            return []
        town, level, gold = self.place[creature]
        same = self.at[(town, level)]

        def owner(cand):  # the cheaper creature of the level whose name the candidate holds
            cand_gold = next(g for g, c in same if c == cand)
            name = self.names[cand].lower().replace("ё", "е")
            return next((c for g, c in same if g < cand_gold and any(w in name for w in self._words(c))), None)

        more = [c for g, c in same if g > gold]
        own = [c for c in more if owner(c) == creature]
        return own or [c for c in more if owner(c) is None]

    def resolve(self, text, ids):
        """The creatures a text names by an upgrade word next to a creature, or by a level next to a town."""
        low = text.lower().replace("ё", "е")
        creatures = [i for i in ids if i in self.place]
        upgrade = bool(UPGRADE_RX.search(low))
        out = []
        if upgrade:
            for creature in creatures:
                out += [u for u in self.upgrades(creature) if u not in out]
        tier = TIER_RX.search(low)
        towns = [i for i in ids if i in self.towns]
        if tier:  # the town next to the level ("т5 инферно", "т3 замка"): by lemma, the matcher may skip it
            near = low[max(0, tier.start() - 30):tier.end() + 30]
            towns += [self.town_of[w] for w in map(self.lemma, WORD.findall(near))
                      if w in self.town_of and self.town_of[w] not in towns]
        if tier and towns and not (creatures and tier.group(0).replace(" ", "") in ("т2", "тир2")):
            level = int(tier.group(1) or tier.group(2))
            for town in towns:
                at = [c for _, c in sorted(self.at.get((town, level), []))]
                if upgrade:  # "апнутый т5 инферно": the upgrades among them
                    at = [c for c in at if any(c in self.upgrades(b) for b in at)]
                out += [c for c in at if c not in out]
        return [c for c in out if c not in ids]


class EntityMatcher:
    def __init__(self, entities, types, common=frozenset(), min_chars=3, slang=None, fuzzy=None, ellipsis=False):
        """slang: [{"alias", "ids"}], reviewed player names; fuzzy: a FuzzyNames (built from name_words());
        ellipsis: read "X или Y дракон" as two names."""
        import spacy
        register_morph_norms()
        self.nlp = spacy.blank("ru")
        self.nlp.add_pipe("morph_norms")
        ruler = self.nlp.add_pipe("entity_ruler", config={"phrase_matcher_attr": "NORM"})
        chosen = [e for e in entities if e["type"] in types]
        self.names = {e["id"]: e["name"] for e in chosen}
        self.en_names = {e["id"]: e.get("en") or e["name"] for e in chosen}
        self.heroes = {e["id"] for e in chosen if e["type"] == "hero"}
        self.groups, self.slang_ids = {}, set()
        patterns = self.patterns(entities, types, common, min_chars)
        self.by_norms, self.heads = {}, set()  # multi-word names by the NORMs of their words; their last words
        registry_keys = set()
        for p in patterns:
            norms = tuple(self._norms(p["pattern"]))
            registry_keys.add(self._key(p["pattern"]))
            if len(norms) > 1:
                self.by_norms.setdefault(norms, p["id"])
                self.heads.add(norms[-1])
        patterns += self.slang_patterns(slang or [], common, registry_keys)
        ruler.add_patterns(patterns)
        self.pattern_texts = [p["pattern"] for p in patterns]
        self.fuzzy = fuzzy
        self.ellipsis = ellipsis
        self.tiers = None  # a TierTable: "апнутая медуза", "т5 инферно" (set by the pipeline)
        self.morph = shared_morph().morph

    def _doc(self, text):
        return self.nlp.get_pipe("morph_norms")(self.nlp.make_doc(text))

    def _norms(self, text):
        return [t.norm_ for t in self._doc(text) if t.is_alpha]

    def _key(self, text):
        """What the ruler tells a name by: the NORMs of all its words, "т2" in "т2 змей" too."""
        return tuple(t.norm_ for t in self._doc(text) if not (t.is_space or t.is_punct))

    def name_words(self):
        """[(word, stem, NORM)] of every word of a name — what FuzzyNames corrects towards."""
        out = set()
        for text in self.pattern_texts:
            for t in self._doc(text):
                if t.is_alpha and CYRILLIC.search(t.lower_) and len(t) >= 4:
                    word = t.lower_.replace("ё", "е")
                    out.add((word, stem(word), t.norm_))
        return sorted(out)

    @staticmethod
    def patterns(entities, types, common, min_chars):
        """One pattern per name; a shared name only for the entity whose own name it is.

        A one-word alias that is a common word of the corpus ("Скорость", an old name
        of Haste; "Существо") would fire on every question: only own names keep it.
        """
        analyzer = shared_morph()
        owners = defaultdict(set)
        for e in entities:
            if e["type"] not in types:
                continue
            for name in [e["name"], e.get("en")] + list(e.get("aliases") or []):
                name = (name or "").strip()
                if len(name) < min_chars or name.startswith("(") or not re.search(r"[^\W\d_]", name):
                    continue
                own = _norm_text(name) in (_norm_text(e["name"]), _norm_text(e.get("en")))
                terms = analyzer.terms(name)
                if not own and len(terms) == 1 and terms[0] in common:
                    continue
                owners[_norm_text(name)].add((e["id"], name, own))
        out = []
        for key, cands in owners.items():
            ids = {c[0] for c in cands}
            if len(ids) > 1:
                own = {c[0] for c in cands if c[2]}
                if len(own) != 1:
                    continue  # ambiguous: no guessing
                ids = own
            entity_id = next(iter(ids))
            name = next(c[1] for c in cands if c[0] == entity_id)
            out.append({"label": PATTERN_LABEL, "pattern": name, "id": entity_id})
        return out + EntityMatcher.oblique_variants(out, analyzer)

    @staticmethod
    def oblique_variants(patterns, analyzer):
        """A pattern again with its words in an oblique case, where the stemmer cuts a word unevenly.

        A word pymorphy does not know gets the Snowball stem as its NORM, and the
        stemmer cuts "голем" to "гол" but "голема" to "голем": the name "Золотой
        голем" never met "золотого голема". The variant with "голема"
        carries the stem of every other case.
        """
        out, seen = [], {p["pattern"].lower() for p in patterns}
        for p in patterns:
            words = p["pattern"].split(" ")
            changed = False
            for i, w in enumerate(words):
                if (CYRILLIC.search(w.lower()) and w.isalpha() and not analyzer.morph.parse(w.lower())[0].is_known
                        and stem(w) != stem(w + "а")):
                    words[i], changed = w + "а", True
            variant = " ".join(words)
            if changed and variant.lower() not in seen:
                seen.add(variant.lower())
                out.append({**p, "pattern": variant})
        return out

    def slang_patterns(self, slang, common, registry_keys, min_chars=2):
        """Patterns of reviewed player names, one per NORM sequence (what the ruler tells apart).

        A name that reads as a registry name stays the registry's; a one-word name
        that is a common word of the corpus would fire on ordinary questions and is
        left out; names that read alike ("некра", "некр": both "некр") name all
        their entities together, and a name of several entities gets a group id
        that analyze() expands.
        """
        analyzer = shared_morph()
        by_key, texts = defaultdict(set), {}
        for entry in slang:
            alias = entry["alias"].strip()
            terms = analyzer.terms(alias)
            if len(alias) < min_chars or not terms:
                continue
            if len(alias.split()) == 1 and terms[0] in common:  # "том огня" is two words, though "том" is a stop word
                continue
            key = self._key(alias)
            ids = set(entry["ids"]) & set(self.names)
            if not key or key in registry_keys or not ids:
                continue
            by_key[key] |= ids
            texts.setdefault(key, alias)
        out = []
        for key, ids in by_key.items():
            pid = f"{GROUP}{len(self.groups)}"  # its own id even for one entity: a match by it is "slang"
            self.groups[pid] = sorted(ids)
            self.slang_ids.add(pid)
            out.append({"label": PATTERN_LABEL, "pattern": texts[key], "id": pid})
        return out

    def _adjective(self, token):
        return token.is_alpha and self.morph.parse(token.lower_)[0].tag.POS in ADJECTIVES

    def analyze(self, text, limit=4):
        """{"ids": the entities the text names, in order of appearance (the longest match wins an overlap),
        "named": {id: "name" | "slang" | "typo" | "ellipsis" | "upgrade"}}."""
        doc = self._doc(text)
        corrected = set()
        if self.fuzzy:
            for t in doc:
                if t.is_alpha:
                    norm = self.fuzzy.correct(t.lower_, t.norm_)
                    if norm and norm != t.norm_:
                        t.norm_ = norm
                        corrected.add(t.i)
        doc = self.nlp.get_pipe("entity_ruler")(doc)
        found, how = [], {}

        def add(pid, kind):
            for one in self.groups.get(pid, [pid]):
                if one not in how:
                    found.append(one)
                    how[one] = kind

        for ent in doc.ents:
            if not ent.ent_id_:
                continue
            if (len(ent) == 1 and ent.ent_id_ in self.heroes and ent.start > 0 and ent[0].norm_ in self.heads
                    and self._adjective(doc[ent.start - 1])):
                continue  # "Кристаллического дракона": a word of a longer name, not the hero Дракон
            if self.ellipsis and len(ent) > 1 and ent.start >= 2 and doc[ent.start - 1].lower_ in CONJUNCTIONS:
                first = doc[ent.start - 2]
                other = self.by_norms.get((first.norm_,) + tuple(t.norm_ for t in ent[1:] if t.is_alpha))
                if first.is_alpha and other and other != ent.ent_id_:  # "Никс и Никс-воин" is not an ellipsis
                    add(other, "ellipsis")
            if any(i in corrected for i in range(ent.start, ent.end)):
                kind = "typo"
            else:
                kind = "slang" if ent.ent_id_ in self.slang_ids else "name"
            add(ent.ent_id_, kind)
        if self.tiers:
            for creature in self.tiers.resolve(text, found):
                add(creature, "upgrade")
        ids = found[:limit]
        return {"ids": ids, "named": {i: how[i] for i in ids}}

    def find(self, text, limit=4):
        """Entity ids named in the text, in order of appearance (longest match wins an overlap)."""
        return self.analyze(text, limit)["ids"]


class EntityRetriever:
    """For every entity a question names: its own chunks (payload `entity`), ranked by the dense query."""

    def __init__(self, matcher, dense, k):
        self.matcher = matcher
        self.dense = dense
        self.k = k
        self.kind = "entities"
        self.collections = []  # it reads the dense collection

    def retrieve_lists(self, query, where=None):
        """where: a Qdrant filter on the payload that every list also obeys (None: none)."""
        ids = self.matcher.find(query)
        if not ids:
            return []
        vector = self.dense.vector(query).astype(np.float32).tolist()
        lists = []
        for entity_id in ids:
            own = models.FieldCondition(key="entity", match=models.MatchValue(value=entity_id))
            res = self.dense.store.client.query_points(
                collection_name=self.dense.collection, query=vector, using="dense", limit=self.k, with_payload=True,
                query_filter=models.Filter(must=[own, where] if where else [own]))
            if res.points:
                lists.append([(p.score, p.payload) for p in res.points])
        return lists
