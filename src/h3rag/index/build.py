"""Embed the chunks of one chunking variant into its own Qdrant collection.

    uv run python -m h3rag.index.build                       # the active variant
    uv run python -m h3rag.index.build --variant struct_rows

The collection is named after the chunk file (<hash>__<model>), so every variant
and every embedding model gets its own collection and they never overwrite each other.
"""
import argparse

from h3rag.chunk.run import chunks_path
from h3rag.config import load_config, on_device, qdrant_url
from h3rag.index.embedder import Embedder
from h3rag.index.qdrant_store import Qdrant, collection_name
from h3rag.jsonl import read_jsonl

MODEL_CONFIG_PATH = "configs/models.yaml"
INDEX_CONFIG_PATH = "configs/index.yaml"


def main():
    parser = argparse.ArgumentParser(description="Index a chunking variant")
    parser.add_argument("--variant", help="a variant from configs/chunking.yaml (default: active)")
    parser.add_argument("--force", action="store_true", help="rebuild an existing collection")
    args = parser.parse_args()

    index_cfg = load_config(INDEX_CONFIG_PATH)
    embedding_model_cfg = load_config(MODEL_CONFIG_PATH)["embedder"]
    path = chunks_path(args.variant)
    if not path.is_file():
        raise SystemExit(f"{path} not found: run make chunk V={args.variant or ''} first")

    chunks = list(read_jsonl(path))
    store = Qdrant(url=qdrant_url(index_cfg))
    collection = collection_name(path, embedding_model_cfg["name"])

    if store.holds(collection, chunks) and not args.force:
        print(f"already indexed: {collection}")
        return
    if store.exists(collection):  # other chunks under the same name, or an upsert cut short: no point of it stays
        print(f"rebuilding {collection}: its points are not the chunks of {path}" if not args.force
              else f"rebuilding {collection}")
        store.delete(collection)
    emb = Embedder(**on_device(embedding_model_cfg))
    store.create_collection(collection, emb.dim)

    vectors = emb.encode_documents([chunk["text"] for chunk in chunks])
    store.upsert(name=collection, vectors=vectors, records=chunks, batch_size=index_cfg["upsert_batch_size"])
    print(f"{len(chunks)} chunks -> {collection}")


if __name__ == "__main__":
    main()
