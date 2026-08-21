"""Index the chunks of a chunking variant for BM25: one Qdrant collection per analyzer.

    uv run python -m h3rag.index.sparse                                   # active variant, analyzer from retrieval.yaml
    uv run python -m h3rag.index.sparse --variant struct_full_cards_links --analyzer spacy

The collection <chunk file stem>__bm25-<analyzer> holds one sparse vector per
chunk: the BM25 term weights of its text (retrieve/lexical.py). Qdrant applies
the IDF at query time. The dense collection is built by index/build.py.
"""
import argparse
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from h3rag.chunk.run import chunks_path  # noqa: E402
from h3rag.config import load_config, qdrant_url  # noqa: E402
from h3rag.index.qdrant_store import (Qdrant, create_sparse_collection, sparse_collection_name,  # noqa: E402
                                      upsert_sparse)
from h3rag.jsonl import read_jsonl  # noqa: E402
from h3rag.retrieve.lexical import BM25, make_analyzer  # noqa: E402

INDEX_CONFIG_PATH = "configs/index.yaml"
RETRIEVAL_CONFIG_PATH = "configs/retrieval.yaml"


def main():
    parser = argparse.ArgumentParser(description="Index a chunking variant for BM25")
    parser.add_argument("--variant", help="a variant from configs/chunking.yaml (default: active)")
    parser.add_argument("--analyzer", help="snowball | morph | spacy (default: configs/retrieval.yaml)")
    parser.add_argument("--force", action="store_true", help="rebuild an existing collection")
    args = parser.parse_args()

    index_cfg, retrieval_cfg = load_config(INDEX_CONFIG_PATH), load_config(RETRIEVAL_CONFIG_PATH)
    path = chunks_path(args.variant)
    if not path.is_file():
        raise SystemExit(f"{path} not found: run make chunk V={args.variant or ''} first")
    chunks = list(read_jsonl(path))
    analyzer = make_analyzer(args.analyzer or retrieval_cfg["analyzer"])
    store = Qdrant(url=qdrant_url(index_cfg))
    collection = sparse_collection_name(path, analyzer.name)
    if store.holds(collection, chunks) and not args.force:
        print(f"already indexed: {collection}")
        return

    started = time.perf_counter()
    terms = analyzer.terms_many([c["text"] for c in chunks])
    bm25 = BM25(**retrieval_cfg["bm25"]).fit(terms)
    vectors = [bm25.doc_vector(t) for t in terms]
    analyzed = time.perf_counter() - started
    if store.exists(collection):
        store.delete(collection)
    create_sparse_collection(store, collection)
    upsert_sparse(store, collection, vectors, chunks, index_cfg["upsert_batch_size"])
    distinct = len({t for doc in terms for t in doc})
    print(f"{len(chunks)} chunks -> {collection}: {distinct} distinct terms, {bm25.avg_len:.0f} terms per chunk, "
          f"analysis {analyzed:.0f} s, total {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
