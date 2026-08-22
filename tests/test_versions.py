from h3rag.retrieve.versions import ANY, VersionDetector, VersionedRetriever

PATTERNS = {"SoD": [r"\bSoD\b", "Shadow of Death"], "HotA": [r"\bHotA\b", r"\bХот[аеуыо]\b"]}


def test_the_detector_finds_the_one_version_a_question_names():
    detector = VersionDetector(PATTERNS)
    assert detector.detect("Какой урон у Армагеддона в SoD?") == "SoD"
    assert detector.detect("Как это работает в Хоте?") == "HotA"
    assert detector.detect("Сколько стоит Охотник за головами?") is None  # "Охот…" is not "Хота"
    assert detector.detect("Чем SoD отличается от HotA?") is None  # two versions: no filter


class FakeRetriever:
    kind, collections = "hybrid:x", ["c"]

    def __init__(self, versions):
        self.versions, self.wheres = versions, []

    def retrieve(self, query, where=None):
        self.wheres.append(where)
        return [(1.0, {"chunk_id": c, "versions": v}) for c, v in self.versions]


HITS = [("a", ["SoD", "HotA"]), ("b", ["SoD", "HotA"]), ("c", ["SoD"]), ("d", ["HotA"])]


def ids(hits):
    return [p["chunk_id"] for _, p in hits]


def test_the_filter_keeps_the_asked_version_and_common_chunks():
    inner = FakeRetriever(HITS)
    retriever = VersionedRetriever(inner, VersionDetector(PATTERNS), filter=True)
    retriever.retrieve("Как работает удача в SoD?")
    condition = inner.wheres[-1].must[0]
    assert condition.key == "versions" and condition.match.any == ["SoD"] and retriever.last_version == "SoD"
    retriever.retrieve("Как работает удача?", version="HotA")  # a caller's version wins
    assert inner.wheres[-1].must[0].match.any == ["HotA"]
    retriever.retrieve("Как работает удача в SoD?", version=ANY)  # no version: no filter
    assert inner.wheres[-1] is None and retriever.last_version is None
    assert retriever.kind == "hybrid:x>versions:detect+filter"


def test_the_boost_lifts_chunks_specific_to_the_asked_version():
    retriever = VersionedRetriever(FakeRetriever(HITS), filter=False, boost=0.05)
    assert ids(retriever.retrieve("q", version="SoD")) == ["c", "a", "b", "d"]  # 1.05 / 63 > 1 / 61
    assert ids(retriever.retrieve("q", version="HotA")) == ["d", "a", "b", "c"]  # 1.05 / 64 > 1 / 61: three up
    assert ids(retriever.retrieve("q")) == ["a", "b", "c", "d"]  # no version, no detector: as it was
    assert VersionedRetriever(FakeRetriever(HITS)).kind == "hybrid:x>versions:filter"
    assert VersionedRetriever(FakeRetriever(HITS), filter=False).kind == "hybrid:x"
