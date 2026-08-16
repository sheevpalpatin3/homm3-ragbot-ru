"""Entity registry: canonical name, type, English name and every known alias.

Sources, strongest first:
1. FizMiG glossary (10.5): the English original plus the name used by every
   Russian localization. The HotA translation is canonical, because FizMiG
   itself uses HotA terminology. A term that no pre-HotA localization names
   exists only in HotA.
2. HotA documentation: the English and the Russian heading of the same section
   name the same entity (new units, heroes, artifacts, objects). This covers
   what the glossary lacks and gives the official HotA Russian name.
"""
import re
from dataclasses import asdict, dataclass, field

MARKS = re.compile(r"\[(SoD|HotA|RoE)\]\s*")


def norm(name):
    """Lookup key: lower case, ё -> е, no version marks, no outer punctuation."""
    name = MARKS.sub("", name or "")
    name = name.lower().replace("ё", "е")
    name = re.sub(r"\s+", " ", name)
    return name.strip(" .,;:*\"«»'’")


def name_variants(text):
    """'Мечник (Рыцарь)' -> ['Мечник (Рыцарь)', 'Мечник', 'Рыцарь']; splits 'A / B' too."""
    text = MARKS.sub("", text or "").strip()
    out = []
    for part in re.split(r"\s+/\s+", text):
        part = part.strip()
        if not part:
            continue
        out.append(part)
        m = re.match(r"^(.*?)\s*\(([^)]*)\)\s*$", part)
        if m:
            out += [m.group(1).strip(), m.group(2).strip()]
    return [v for v in out if v]


TRANSLIT = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                    ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p",
                     "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"]))


def slug(text):
    """'Archangel' -> 'archangel'; a Russian name is transliterated ('Шпионаж' -> 'shpionazh')."""
    text = "".join(TRANSLIT.get(ch, ch) for ch in (text or "").lower())
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "x"


STEM_ENDINGS = "аеиоуыэюяйь"


def stem_key(text):
    """An inflection-tolerant key: every word without its ending of vowels, й and ь.

    "Адские гончие" and "Адская гончая" both give "адск гонч", "Грифоны" and
    "Грифон" give "грифон". Crude, so it only backs up an exact lookup, only
    within given types, and only when it names a single entity.
    """
    words = re.findall(r"[a-zа-я0-9]+(?:-[a-zа-я0-9]+)*", norm(text))
    stems = []
    for word in words:
        parts = [p.rstrip(STEM_ENDINGS) for p in word.split("-")]
        stems.append("-".join(s if len(s) >= 2 else p for s, p in zip(parts, word.split("-"))))
    return " ".join(stems)


def cell_words(text):
    """The words of a table cell without version marks, footnote stars and notes in brackets."""
    text = MARKS.sub("", text or "")
    text = re.sub(r"\([^)]*\)?", " ", text).replace("*", " ")
    return text.split()


def is_english_name(text):
    """The glossary's English column holds "-" or a note like "(Слабость Стрекоз)" when there is no name."""
    return bool(re.search(r"[A-Za-z]", text or ""))


@dataclass
class Entity:
    id: str
    type: str
    name: str  # canonical (Russian, HotA terminology)
    en: str | None
    aliases: list[str] = field(default_factory=list)
    versions: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)

    def add_alias(self, alias):
        alias = (alias or "").strip()
        if alias and norm(alias) not in {norm(a) for a in self.aliases}:
            self.aliases.append(alias)


class Registry:
    def __init__(self):
        self.entities = {}
        self.index = {}  # norm(alias) -> [entity id]
        self.stems = {}  # stem_key(alias) -> [entity id]

    def add(self, entity):
        """Add an entity, or merge aliases and sources into the one with the same id."""
        if entity.id in self.entities:
            existing = self.entities[entity.id]
            for a in entity.aliases:
                existing.add_alias(a)
            for s in entity.sources:
                if s not in existing.sources:
                    existing.sources.append(s)
            entity = existing
        else:
            self.entities[entity.id] = entity
        for alias in [entity.name, entity.en] + entity.aliases:
            for v in name_variants(alias or ""):
                if not re.search(r"[^\W\d_]", v):
                    continue  # "1-4" (from "Few (1-4)") is not a name
                for index, key in ((self.index, norm(v)), (self.stems, stem_key(v))):
                    ids = index.setdefault(key, [])
                    if entity.id not in ids:
                        ids.append(entity.id)
        return entity

    def by_en(self, en, etype):
        for eid in self.index.get(norm(en), []):
            e = self.entities[eid]
            if e.type == etype and e.en and norm(e.en) == norm(en):
                return e
        return None

    def lookup_canonical(self, text, types):
        """Entity whose canonical Russian or English name is `text`, trying `types` in order.

        Stricter than lookup(): a section title "БАШНЯ" must not resolve to the
        Guardhouse just because one old translation called it "Башня".
        """
        for etype in types:
            for variant in name_variants(text):
                key = norm(variant)
                for eid in self.index.get(key, []):
                    e = self.entities[eid]
                    if e.type == etype and key in (norm(e.name), norm(e.en)):
                        return e
        return None

    def pick(self, ids, key, keyfn=norm):
        """One entity of several candidates: the only one, or the only one whose own name gives `key`.

        Old translations reuse names: "Арбалетчик" is the HotA name of the Archer
        and an old name of the Marksman. FizMiG writes HotA names, so the entity
        whose canonical (or English) name it is wins over the one with an alias.
        """
        ids = list(dict.fromkeys(ids))
        if len(ids) == 1:
            return self.entities[ids[0]]
        own = [i for i in ids if key in (keyfn(self.entities[i].name), keyfn(self.entities[i].en or ""))]
        return self.entities[own[0]] if len(own) == 1 else None

    def lookup(self, text, prefer_type=None):
        """Entity named by `text`; None when unknown or ambiguous."""
        for variant in name_variants(text):
            key = norm(variant)
            ids = self.index.get(key, [])
            if not ids:
                continue
            if prefer_type:
                typed = [i for i in ids if self.entities[i].type == prefer_type]
                entity = self.pick(typed, key) if typed else None
                if entity:
                    return entity
            entity = self.pick(ids, key)
            if entity:
                return entity
        return None

    def find(self, text, types):
        """The single entity of one of `types` named by `text`, exactly or up to word endings."""
        for index, key, keyfn in ((self.index, norm(text), norm), (self.stems, stem_key(text), stem_key)):
            ids = [i for i in index.get(key, []) if self.entities[i].type in types]
            if ids:
                return self.pick(ids, key, keyfn)  # None when still ambiguous: no guessing
        return None

    def lookup_prefix(self, text, etype):
        """Entity of `etype` named by the longest leading words of a cell.

        A FizMiG cell often holds the HotA name and an older one, sometimes with a
        footnote star or a note: "Книга заклинаний Книга магии", "Упокоить нежить*
        Уничтожение мертвецов (...)", "Орлиный глаз Зоркость".
        """
        words = cell_words(text)
        for n in range(len(words), 0, -1):
            entity = self.find(" ".join(words[:n]), (etype,))
            if entity:
                return entity
        return None

    def segment(self, text, types, longest=4):
        """Every entity of `types` a cell names, left to right: "Лидерство Удача" -> two skills.

        At each word the longest run of up to `longest` words that names an entity
        wins; a word that starts no name is skipped.
        """
        words, found, i = cell_words(text), [], 0
        while i < len(words):
            for n in range(min(longest, len(words) - i), 0, -1):
                entity = self.find(" ".join(words[i:i + n]), types)
                if entity:
                    if entity.id not in found:
                        found.append(entity.id)
                    i += n
                    break
            else:
                i += 1
        return found

    def records(self):
        return [asdict(e) for e in sorted(self.entities.values(), key=lambda e: e.id)]


def add_glossary(registry, entries, category_types, default_versions):
    for e in entries:
        etype = category_types.get(e["category"] or "")
        if not etype:
            continue
        name = e["hota"] or (e["variants"][0] if e["variants"] else e["en"])
        en = e["en"] if is_english_name(e["en"]) else None
        hota_only = e.get("older_translations", 1) == 0
        entity = Entity(
            id=f"{etype}:{slug(en or name)}",  # several abilities have no English name at all
            type=etype,
            name=name,
            en=en,
            versions=["HotA"] if hota_only else list(default_versions),
            sources=["fizmig_glossary"],
        )
        for alias in [name, en] + e["variants"]:
            if alias and not alias.strip().startswith("("):  # "(нет в описании)" is a note
                entity.add_alias(alias)
        registry.add(entity)


def hota_doc_pairs(docs):
    """{english id path: {"en": doc, "ru": doc}} for the HotA documentation."""
    pairs = {}
    for d in docs:
        _, lang, path = d.doc_id.split(":", 2)
        pairs.setdefault(path, {})[lang] = d
    return pairs


def _entity_rule(path, entity_paths):
    """Which rule names the entity of a section: a regex string means "the section
    title is the name"; {path, name_from: root} means "the top heading is the name"
    ("Cove > General" is about the Cove town)."""
    for rule in entity_paths:
        if isinstance(rule, str):
            if re.search(rule, path):
                return "title"
        elif re.search(rule["path"], path):
            return rule.get("name_from", "title")
    return None


def add_hota_docs(registry, docs, type_of_path, entity_paths):
    """Add one entity per entity section; returns {path: entity id}."""
    by_path = {}
    for path, pair in hota_doc_pairs(docs).items():
        name_from = _entity_rule(path, entity_paths)
        if name_from is None:
            continue
        etype = type_of_path(path)
        en_doc, ru_doc = pair.get("en"), pair.get("ru")
        if not etype or en_doc is None:
            continue
        en_title = _entity_title(en_doc, name_from)
        existing = registry.by_en(en_title, etype)
        name = _entity_title(ru_doc, name_from) if ru_doc is not None else en_title
        entity = Entity(
            id=existing.id if existing else f"{etype}:{slug(en_title)}",
            type=etype,
            name=existing.name if existing else name,
            en=en_title,
            # a known entity keeps its versions: the HotA docs also describe changes
            # to original objects and towns (Monoliths, Fortress), which exist in SoD
            versions=existing.versions if existing else ["HotA"],
            sources=["hota_doc"],
        )
        for alias in (name, en_title):
            entity.add_alias(alias)
        by_path[path] = registry.add(entity).id
    return by_path


def _entity_title(doc, name_from):
    return doc.section_path[0] if name_from == "root" else doc.title
