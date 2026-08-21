"""BM25 over a Qdrant sparse collection (index/sparse.py builds it)."""
from h3rag.index.qdrant_store import search_sparse
from h3rag.retrieve.lexical import query_vector


class SparseRetriever:
    def __init__(self, analyzer, store, collection, top_k):
        self.analyzer = analyzer
        self.store = store
        self.collection = collection
        self.top_k = top_k
        self.kind = f"sparse:{analyzer.name}"
        self.collections = [collection]

    def retrieve(self, query, where=None):
        """where: a Qdrant filter on the payload (None: all chunks)."""
        indices, values = query_vector(self.analyzer.terms(query))
        return search_sparse(self.store, self.collection, indices, values, self.top_k, where)
