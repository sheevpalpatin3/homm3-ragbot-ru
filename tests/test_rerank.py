from h3rag.retrieve.rerank import RerankingRetriever


class FakeRetriever:
    kind, collections = "hybrid:x", ["c"]

    def __init__(self, ids):
        self.ids = ids

    def retrieve(self, query, where=None):
        return [(1 / (i + 1), {"chunk_id": c, "text": c}) for i, c in enumerate(self.ids)]


class FakeReranker:
    name = "fake"

    def __init__(self, scores):
        self.scores, self.read = scores, []

    def score(self, query, texts):
        self.read.append(texts)
        return [self.scores.get(t, 0.0) for t in texts]


def test_the_head_is_reordered_and_the_tail_keeps_its_place():
    reranker = FakeReranker({"c": 3.0, "b": 1.0})
    retriever = RerankingRetriever(FakeRetriever(["a", "b", "c", "d", "e"]), reranker, depth=3, top_k=5)
    hits = retriever.retrieve("q")
    assert [p["chunk_id"] for _, p in hits] == ["c", "b", "a", "d", "e"]
    assert reranker.read == [["a", "b", "c"]]  # only the head is read
    assert hits[0][0] == 3.0 and hits[3][0] == 1 / 4  # the tail keeps the retriever's scores
    assert set(retriever.last_ms) == {"retrieve", "rerank"}
    assert retriever.kind == "hybrid:x>rerank:fake@3" and retriever.collections == ["c"]


def test_a_tie_keeps_the_retrieval_order_and_top_k_cuts():
    retriever = RerankingRetriever(FakeRetriever(["a", "b", "c"]), FakeReranker({}), depth=50, top_k=2, label="m")
    assert [p["chunk_id"] for _, p in retriever.retrieve("q")] == ["a", "b"]
    assert retriever.kind == "hybrid:x>rerank:m@50"


def test_the_retrievers_vote_is_fused_with_the_rerankers():
    retriever = RerankingRetriever(FakeRetriever(["a", "b", "c", "d", "e"]), FakeReranker({"c": 3.0, "b": 1.0}),
                                   depth=3, top_k=5, weight=1.0)
    hits = retriever.retrieve("q")
    # c: 1/61 + 1/63 ties a: 1/63 + 1/61, the reranker's choice first; b: 2/62 is less
    assert [p["chunk_id"] for _, p in hits] == ["c", "a", "b", "d", "e"]
    assert hits[0][1]["rerank_score"] == 3.0 and "rerank_score" not in hits[3][1]
    assert retriever.kind == "hybrid:x>rerank:fake@3+rrf:1"
