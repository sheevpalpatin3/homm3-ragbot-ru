import random

import httpx
import pytest

from h3rag.retrieve.hybrid import HybridRetriever, rrf

QDRANT = "http://127.0.0.1:6333"  # not localhost: ~2 s a request on Windows (configs/index.yaml)


def qdrant_up():
    try:
        return httpx.get(QDRANT, timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


def test_rrf_adds_reciprocal_ranks():
    fused = rrf([["a", "b", "c"], ["b", "d"]], k=60)
    assert [d for d, _ in fused] == ["b", "a", "d", "c"]
    assert dict(fused)["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert [d for d, _ in rrf([["a"], ["b"]], k=60)] == ["a", "b"]  # a tie: the earlier list first
    assert dict(rrf([["a"], ["b"]], k=60, weights=[1, 2]))["b"] == pytest.approx(2 / 61)


class Fake:
    def __init__(self, kind, ids):
        self.kind, self.collections, self.ids = kind, [kind], ids

    def retrieve(self, query, where=None):
        return [(1 / (i + 1), {"chunk_id": c}) for i, c in enumerate(self.ids)]


def test_hybrid_retriever_fuses_and_keeps_payloads():
    hybrid = HybridRetriever([Fake("dense", ["a", "b", "c"]), Fake("sparse:x", ["b", "d"])], k=60, top_k=3)
    hits = hybrid.retrieve("q")
    assert [p["chunk_id"] for _, p in hits] == ["b", "a", "d"]
    assert hybrid.kind == "hybrid:dense+sparse:x" and hybrid.collections == ["dense", "sparse:x"]


@pytest.mark.skipif(not qdrant_up(), reason="Qdrant is not running (make up)")
def test_rrf_matches_qdrant_fusion():
    """Qdrant's own RRF over two prefetches is the oracle for the hand-written one.

    Qdrant counts ranks from 0 (1 / (k + position)), the RRF paper from 1, so
    Qdrant's k = 61 is our k = 60.
    """
    from qdrant_client import QdrantClient, models
    client, name = QdrantClient(url=QDRANT, timeout=30), "test_rrf_oracle"
    rng = random.Random(7)
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name, vectors_config={"dense": models.VectorParams(size=8, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    try:
        points = []
        for i in range(40):
            terms = sorted(rng.sample(range(30), 4))
            points.append(models.PointStruct(id=i, payload={"chunk_id": f"c{i}"}, vector={
                "dense": [rng.uniform(-1, 1) for _ in range(8)],
                "bm25": models.SparseVector(indices=terms, values=[rng.uniform(0.5, 2) for _ in terms])}))
        client.upsert(name, points=points, wait=True)
        dense_q = [rng.uniform(-1, 1) for _ in range(8)]
        sparse_q = models.SparseVector(indices=[1, 5, 9, 13], values=[1.0, 1.0, 1.0, 1.0])
        dense = client.query_points(name, query=dense_q, using="dense", limit=10).points
        sparse = client.query_points(name, query=sparse_q, using="bm25", limit=10).points
        ours = dict(rrf([[p.id for p in dense], [p.id for p in sparse]], k=60))
        fused = client.query_points(name, prefetch=[
            models.Prefetch(query=dense_q, using="dense", limit=10),
            models.Prefetch(query=sparse_q, using="bm25", limit=10)],
            query=models.RrfQuery(rrf=models.Rrf(k=61)), limit=20).points
        theirs = {p.id: p.score for p in fused}
        assert set(theirs) == set(ours)
        assert all(theirs[i] == pytest.approx(ours[i], rel=1e-5) for i in ours)
    finally:
        client.delete_collection(name)


def test_a_retriever_limited_to_a_language_sits_out_other_queries():
    from h3rag.retrieve.hybrid import query_language
    assert query_language("Сколько здоровья у Archangel?") == "ru" and query_language("Archangel health?") == "en"
    hybrid = HybridRetriever([Fake("dense", ["a", "b", "c"]), Fake("sparse:x", ["d", "b"])], k=60, top_k=3,
                             langs=[None, ["ru"]])
    assert [p["chunk_id"] for _, p in hybrid.retrieve("Кто сильнее?")] == ["b", "a", "d"]
    assert [p["chunk_id"] for _, p in hybrid.retrieve("Who is stronger?")] == ["a", "b", "c"]  # dense alone
    assert hybrid.kind == "hybrid:dense+sparse:x[ru]"
