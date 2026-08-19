from qdrant_client import QdrantClient, models
import uuid
import numpy as np
from pathlib import Path


def collection_name(chunks_path, model_name):
    model_short = model_name.split("/")[-1].lower()
    return f"{Path(chunks_path).stem}__{model_short}"


class Qdrant:
    def __init__(self, url):
        self.client = QdrantClient(url=url)


    def exists(self, name):
        return self.client.collection_exists(name)

    def create_collection(self, name, dim):
        self.client.create_collection(
            collection_name=name,
            vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        )

    def upsert(self, name, vectors, records, batch_size):
        
        data = list(zip(vectors, records))

        for chunk_start in range(0, len(data), batch_size):
            pairs = data[chunk_start:chunk_start+batch_size]
            points = [models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, record["chunk_id"])),
                vector={"dense": vector.astype(np.float32).tolist()},
                payload=record
            )
            for vector, record in pairs]
            
            self.client.upsert(collection_name=name, points=points)

    def count(self, name):
        return self.client.count(collection_name=name, exact=True).count

    def delete(self, name):
        self.client.delete_collection(name)

    def holds(self, name, records):
        """Whether the collection's points are exactly `records`, payload by payload.

        The count alone does not say it: a chunk file rebuilt in place (make chunk ARGS=--force after a
        change of the chunker) keeps its name and may keep its size, with other texts inside.
        """
        if not self.exists(name) or self.count(name) != len(records):
            return False
        want = {record["chunk_id"]: record for record in records}
        offset = None
        while True:
            points, offset = self.client.scroll(collection_name=name, limit=256, offset=offset, with_payload=True,
                                                with_vectors=False, timeout=60)
            if any(want.get((point.payload or {}).get("chunk_id")) != point.payload for point in points):
                return False
            if offset is None:
                return True

    def search(self, name, vector, top_k, query_filter=None):
        res = self.client.query_points(collection_name=name, query=vector.astype(np.float32).tolist(), using="dense",
                                        limit=top_k, with_payload=True, query_filter=query_filter)
        return [(point.score, point.payload) for point in res.points]
    


def sparse_collection_name(chunks_path, analyzer):
    """<chunk file stem>__bm25-<analyzer>: the BM25 index of a chunking variant under one analyzer."""
    return f"{Path(chunks_path).stem}__bm25-{analyzer}"


SPARSE = "bm25"


def create_sparse_collection(store, name):
    """A collection with one sparse vector whose query weights Qdrant multiplies by the term IDF."""
    store.client.create_collection(
        collection_name=name, vectors_config={},
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )


def upsert_sparse(store, name, vectors, records, batch_size):
    for start in range(0, len(records), batch_size):
        points = [models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, record["chunk_id"])),
                                     vector={SPARSE: models.SparseVector(indices=ids, values=values)},
                                     payload=record)
                  for (ids, values), record in zip(vectors[start:start + batch_size], records[start:start + batch_size])]
        store.client.upsert(collection_name=name, points=points)


def search_sparse(store, name, indices, values, top_k, query_filter=None):
    if not indices:
        return []  # a query of stop words only
    res = store.client.query_points(collection_name=name, query=models.SparseVector(indices=indices, values=values),
                                    using=SPARSE, limit=top_k, with_payload=True, query_filter=query_filter)
    return [(point.score, point.payload) for point in res.points]
