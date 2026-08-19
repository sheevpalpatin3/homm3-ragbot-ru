class DenseRetriever:
    def __init__(self, embedder, store, collection, top_k):
        self.embedder = embedder
        self.store = store
        self.collection = collection
        self.top_k = top_k
        self.kind = "dense"
        self.collections = [collection]


    def vector(self, query):
        """The query embedding; the last one is kept, so a second user of the same query does not pay twice."""
        if getattr(self, "_last", None) and self._last[0] == query:
            return self._last[1]
        vec = self.embedder.encode_queries([query])[0]
        self._last = (query, vec)
        return vec

    def retrieve(self, query, where=None):
        """where: a Qdrant filter on the payload (None: all chunks)."""
        vec = self.vector(query)
        res = self.store.search(self.collection, vec, self.top_k, where)
        return res
        