"""Cross-encoder reranking: the head of a ranking re-ordered by a model that reads the question and the chunk together.

The retrievers before it score a question and a chunk apart: a vector each
(dense), term weights (BM25), and the fusion looks at ranks only. A
cross-encoder reads the pair as one input, so it sees which part of the chunk
answers the question. That is more precise and costs a model pass per
candidate, so it reads only the head of the ranking (`depth` candidates). The
rest stay behind the head in their retrieval order: recall at `depth` and below
does not change, and the cost is bounded.

The reranker judges every chunk alone. A question whose answer is spread over
two chunks ("Кто дороже: Монах или Маг?" needs the price of each) gets neither
chunk on top: a table that merely names both wins. So the retriever keeps a
vote (`weight`): the head is ordered by RRF over the reranker's order and the
retriever's, which keeps the per-entity lists of the hybrid in play.
"""
import time

from h3rag.retrieve.hybrid import rrf


class Reranker:
    """A sentence-transformers CrossEncoder: a score per (query, text) pair, higher is more relevant.

    bge-reranker-v2-m3 is a classifier over the pair. Qwen3-Reranker is a causal
    LM: the score is the logit of "yes" minus that of "no" after an instruction
    (`prompt`; None keeps the model's own).
    """

    def __init__(self, name, revision=None, device="cuda", dtype="float16", batch_size=8, max_length=1024,
                 prompt=None):
        import torch
        from sentence_transformers import CrossEncoder
        self.name = name
        self.batch_size = batch_size
        self.prompt = prompt
        self.model = CrossEncoder(name, revision=revision, device=device, max_length=max_length,
                                  model_kwargs={"torch_dtype": getattr(torch, dtype)})

    def score(self, query, texts):
        if not texts:
            return []
        extra = {"prompt": self.prompt} if self.prompt else {}
        scores = self.model.predict([(query, text) for text in texts], batch_size=self.batch_size,
                                    show_progress_bar=False, convert_to_numpy=True, **extra)
        return [float(s) for s in scores]


class RerankingRetriever:
    """A retriever whose first `depth` hits are re-ordered with a reranker.

    weight 0: the head in the reranker's order. weight w > 0: the head in the
    order of RRF (with k) over the reranker's order and the retriever's, the
    latter weighing w (the reranker 1); a tie goes to the reranker's choice. The
    head's hits carry `rerank_score` in their payload; the tail keeps the
    retriever's order and scores. The inner retriever must bring at least
    `depth` hits. `last_ms` holds the time of each step of the last query: the
    cost of the reranker is measured, not guessed from two runs.
    """

    def __init__(self, retriever, reranker, depth, top_k, label=None, weight=0.0, k=60):
        self.retriever = retriever
        self.reranker = reranker
        self.depth = depth
        self.top_k = top_k
        self.weight = weight
        self.k = k
        vote = f"+rrf:{weight:g}" if weight else ""
        self.kind = f"{retriever.kind}>rerank:{label or reranker.name}@{depth}{vote}"
        self.collections = retriever.collections
        self.last_ms = None

    def retrieve(self, query, **options):
        """options (a version, say) go to the inner retriever."""
        started = time.perf_counter()
        hits = self.retriever.retrieve(query, **options)
        retrieved = time.perf_counter()
        head, tail = hits[:self.depth], hits[self.depth:]
        scores = self.reranker.score(query, [payload["text"] for _, payload in head])
        payloads = [dict(payload, rerank_score=s) for (_, payload), s in zip(head, scores)]
        order = sorted(range(len(head)), key=lambda i: -scores[i])  # stable: a tie keeps the retrieval order
        if self.weight:
            ranked = [(score, payloads[i]) for i, score in rrf([order, range(len(head))], self.k, [1.0, self.weight])]
        else:
            ranked = [(scores[i], payloads[i]) for i in order]
        self.last_ms = {"retrieve": (retrieved - started) * 1000, "rerank": (time.perf_counter() - retrieved) * 1000}
        return (ranked + tail)[:self.top_k]
