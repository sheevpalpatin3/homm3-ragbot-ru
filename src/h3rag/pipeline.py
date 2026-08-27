"""The retrieval pipeline as configured: what `make ask` answers from and `make eval` measures.

Both build it here, so the evaluation measures exactly what the assistant runs.
`mode` (configs/retrieval.yaml, or an override) picks dense, sparse (BM25) or
hybrid retrieval; `versions` filters it to the version a question asks about;
`reranker` puts a cross-encoder over the head of its ranking; `dedup` passes over
a source that repeats one taken before it; `query` reads the question the way
players write it (slang, typos, ellipses) and rewrites it for all of them. The retriever has .retrieve(query, version=None) -> [(score,
payload)], .kind (for run records) and .collections. `make_assistant` puts the
generator over it: what `make ask` answers and `make eval-answers` measures.
"""
import os

from h3rag.chunk.run import CONFIG_PATH as CHUNKING_CONFIG, chunks_path
from h3rag.config import load_config, on_device, qdrant_url
from h3rag.generate.agent import Agent, MultiHop, search_tool
from h3rag.generate.answer import Generator
from h3rag.generate.assistant import ROUTES, Assistant
from h3rag.generate.llm import LLM
from h3rag.index.embedder import Embedder
from h3rag.index.qdrant_store import Qdrant, collection_name, sparse_collection_name
from h3rag.jsonl import read_jsonl
from h3rag.retrieve.dedup import DedupRetriever
from h3rag.retrieve.dense import DenseRetriever
from h3rag.retrieve.entities import (EntityMatcher, EntityRetriever, FuzzyNames, TierTable, common_terms,
                                     corpus_vocabulary)
from h3rag.retrieve.hybrid import HybridRetriever
from h3rag.retrieve.lexical import make_analyzer
from h3rag.retrieve.rerank import Reranker, RerankingRetriever
from h3rag.retrieve.slang import CanonicalQuery, TermSlang, load_slang
from h3rag.retrieve.sparse import SparseRetriever
from h3rag.retrieve.versions import VersionDetector, VersionedRetriever

RETRIEVAL_CONFIG = "configs/retrieval.yaml"
MODELS_CONFIG = "configs/models.yaml"
PROMPTS_CONFIG = "configs/prompts.yaml"
AGENT_CONFIG = "configs/agent.yaml"
INDEX_CONFIG = "configs/index.yaml"
MODES = ("dense", "sparse", "hybrid")
QUERY_PARTS = ("slang", "fuzzy", "ellipsis", "tiers", "rewrite")  # cfg["query"]: each can be switched off for a run


def retrieval_config(mode=None, analyzer=None, entities=None, reranker=None, rerank_depth=None,
                     rerank_weight=None, versions=None, query_off=None, query=None, dedup=None):
    """configs/retrieval.yaml with the overrides applied (`versions`: a dict over its `versions`; `query`: a dict
    over its `query`; `query_off`: parts of `query` to switch off, from QUERY_PARTS; `dedup`: its threshold,
    0 switches it off)."""
    cfg = load_config(RETRIEVAL_CONFIG)
    cfg["mode"] = mode or cfg.get("mode", "dense")
    cfg["analyzer"] = analyzer or cfg.get("analyzer", "snowball")
    if entities is not None:
        cfg["entity_lists"] = entities
    cfg["reranker"] = reranker or os.environ.get("H3RAG_RERANKER") or cfg.get("reranker") or "none"
    if rerank_depth is not None:
        cfg["rerank_depth"] = rerank_depth
    if rerank_weight is not None:
        cfg["rerank_weight"] = rerank_weight
    cfg["versions"] = {**(cfg.get("versions") or {}), **(versions or {})}
    cfg["dedup"] = dict(cfg.get("dedup") or {"threshold": None})
    if dedup is not None:
        cfg["dedup"]["threshold"] = dedup or None
    cfg["query"] = {**(cfg.get("query") or {}), **(query or {})}
    for part in query_off or []:
        if part not in QUERY_PARTS:
            raise SystemExit(f"unknown query part {part!r}; known: {', '.join(QUERY_PARTS)}")
        cfg["query"][part] = None
    if cfg["mode"] not in MODES:
        raise SystemExit(f"unknown retrieval mode {cfg['mode']!r}; known: {', '.join(MODES)}")
    known = load_config(MODELS_CONFIG).get("rerankers") or {}
    if cfg["reranker"] != "none" and cfg["reranker"] not in known:
        raise SystemExit(f"unknown reranker {cfg['reranker']!r}; known: none, {', '.join(known)}")
    return cfg


def make_retriever(variant=None, top_k=None, mode=None, analyzer=None, entities=None, reranker=None,
                   rerank_depth=None, rerank_weight=None, versions=None, query_off=None, query=None, dedup=None,
                   window=None):
    """A retriever over the collections of a chunking variant (None: the active one).

    With dedup, the first `window` hits (default cfg["top_k"], the context the generator reads) do not repeat
    one another, whatever top_k the caller asks for: the evaluation reads deeper than the context. The
    assistant's window is wider: its second chance reads the next hits too, and the first ones stay
    the same, since they are taken greedily down the ranking.
    """
    cfg = retrieval_config(mode, analyzer, entities, reranker, rerank_depth, rerank_weight, versions, query_off,
                           query, dedup)
    top_k = top_k or cfg["top_k"]
    threshold = cfg["dedup"].get("threshold")
    inner_k = max(top_k, cfg["rerank_depth"]) if threshold else top_k  # replacements for the passed-over sources
    lists = cfg["mode"] == "hybrid" and cfg.get("entity_lists")
    matcher, terms = entity_matcher(cfg) if lists or cfg["query"].get("rewrite") else (None, None)
    if cfg["reranker"] == "none":
        retriever = versioned(cfg, first_stage(cfg, variant, inner_k, matcher))
    else:
        depth = cfg["rerank_depth"]
        model = Reranker(**on_device(load_config(MODELS_CONFIG)["rerankers"][cfg["reranker"]]))
        retriever = RerankingRetriever(versioned(cfg, first_stage(cfg, variant, max(inner_k, depth), matcher)),
                                       model, depth, inner_k, label=cfg["reranker"],
                                       weight=cfg.get("rerank_weight", 0.0), k=cfg["rrf_k"])
    if threshold:
        retriever = DedupRetriever(retriever, threshold, window or cfg["top_k"], top_k)
    rewrite = cfg["query"].get("rewrite")  # "added" (true) | "all" | off
    if matcher and rewrite:
        return CanonicalQuery(retriever, matcher, terms, mode="all" if rewrite == "all" else "added")
    return retriever


def entity_matcher(cfg):
    """The entity matcher of cfg and the term slang (or None): the registry, and how players write by cfg["query"]."""
    texts = [d["text"] for p in load_config(CHUNKING_CONFIG)["inputs"] for d in read_jsonl(p)]
    df, words = corpus_vocabulary(texts)
    common = common_terms(texts, cfg["entity_common_share"], df)
    entities = list(read_jsonl(cfg["entities_file"]))
    q = cfg.get("query") or {}
    aliases, term_list = [], []
    if q.get("slang"):
        if os.path.isfile(q["slang"]):
            aliases, term_list = load_slang(q["slang"], entities)
        else:  # a fresh clone before a player's review: names and typos still work
            print(f"WARN {q['slang']} not found: no player slang (scripts/apply_review.py writes it)")
    matcher = EntityMatcher(entities, set(cfg["entity_types"]), common, slang=aliases, ellipsis=bool(q.get("ellipsis")))
    if q.get("fuzzy"):
        matcher.fuzzy = FuzzyNames(matcher.name_words(), set(df), words, q["fuzzy"].get("limits", ((5, 1), (9, 2))))
    if q.get("tiers"):  # "апнутая медуза", "т5 инферно": creatures by town and level, off the creature cards
        cards = [c for c in read_jsonl(chunks_path(None))
                 if c["chunk_id"].startswith("card:creature:") and "#" not in c["chunk_id"]]
        matcher.tiers = TierTable(cards, {e["id"]: e["name"] for e in entities if e["type"] == "town"}, matcher.names)
    taken = {name.lower().replace("ё", "е") for name in matcher.pattern_texts}
    return matcher, (TermSlang(term_list, common, taken) if term_list else None)


def second_chance_settings(cfg, on=None):
    """The second chance's settings ({"sources", "search"}) from configs/models.yaml generator.second_chance, or
    None when it is off: as its `enabled` says (on when it says nothing), unless `on` is True or False."""
    if not cfg or not (cfg.get("enabled", True) if on is None else on):
        return None
    return {key: value for key, value in cfg.items() if key != "enabled"}


def agent_settings(cfg, route=None, guard=None):
    """The agent's settings from configs/agent.yaml, or None when it is off: as its `route` says, unless `route`
    ("off" or one of ROUTES) is given; `guard` (True or False) overrides its own."""
    route = cfg.get("route") if route is None else route
    if not route or route == "off":
        return None
    if route not in ROUTES:
        raise SystemExit(f"unknown agent route {route!r}; known: off, {', '.join(ROUTES)}")
    return {**cfg, "route": route, "guard": bool(cfg.get("guard")) if guard is None else guard}


def make_assistant(variant=None, top_k=None, cache_dir=None, llm_options=None, second_chance=None, agent=None,
                   guard=None, **retrieval):
    """The assistant over make_retriever(variant, **retrieval): retrieval, the refusal gate, generation, the
    second chance after a refusal (configs/models.yaml generator.second_chance; second_chance=True or False
    overrides its `enabled`) and the agent (configs/agent.yaml; agent="off" or a route, guard=True or False
    override its own).

    top_k: the sources of the first answer (default configs/retrieval.yaml top_k); the retriever brings as many
    as the second chance or a search of the agent reads, when that is more. cache_dir: keep the model's answers
    on disk (evaluation, the service); None asks the model every time. llm_options: timeout, max_retries,
    concurrency of the model's calls (the service; evaluation keeps the SDK's).
    """
    gen = load_config(MODELS_CONFIG)["generator"]
    llm = LLM.from_config(gen, cache_dir, **(llm_options or {}))
    cfg = retrieval_config(**retrieval)
    cut = bool(cfg["versions"].get("cut"))  # the sources in the asked version
    k = top_k or cfg["top_k"]
    second = second_chance_settings(gen.get("second_chance"), second_chance)
    agent_cfg = agent_settings(load_config(AGENT_CONFIG), agent, guard)
    depth = max(k, second["sources"] if second else k, 2 * agent_cfg["per_search"] if agent_cfg else k)
    retriever = make_retriever(variant, depth, window=depth, **retrieval)
    system = load_config(PROMPTS_CONFIG)["system_prompt"]
    helper = None
    if agent_cfg:
        helper = Agent(retriever, llm, system + agent_cfg["rules"], search_tool(agent_cfg["tool"]), k=k,
                       searches=agent_cfg["searches"], per_search=agent_cfg["per_search"],
                       threshold=cfg["dedup"].get("threshold"), cut_versions=cut)
    return Assistant(retriever, Generator(llm, system, cut), gen.get("refuse_below"), k=k, second=second,
                     agent=helper, route=agent_cfg and agent_cfg["route"],
                     multi_hop=MultiHop(agent_cfg.get("multi_hop")) if agent_cfg else None,
                     guard=bool(agent_cfg and agent_cfg["guard"]))


def versioned(cfg, retriever):
    """The retriever behind the version filter and boost of cfg["versions"] (all off: it passes through)."""
    v = cfg["versions"]
    detector = VersionDetector(v["patterns"]) if v.get("detect") else None
    return VersionedRetriever(retriever, detector, v.get("filter", False), v.get("boost", 0.0), cfg["rrf_k"],
                              v.get("field", "versions"))


def first_stage(cfg, variant, top_k, matcher=None):
    """The retriever the reranker reads from: dense, sparse or hybrid, by cfg["mode"] (matcher: the entity lists')."""
    store = Qdrant(url=qdrant_url(load_config(INDEX_CONFIG)))
    path = chunks_path(variant)
    hint = f" V={variant}" if variant else ""

    def dense(k):
        embedder_cfg = load_config(MODELS_CONFIG)["embedder"]
        collection = collection_name(path, embedder_cfg["name"])
        if not store.exists(collection):
            raise SystemExit(f"collection {collection} not found: run make index{hint}")
        return DenseRetriever(embedder=Embedder(**on_device(embedder_cfg)), store=store, collection=collection,
                              top_k=k)

    def sparse(k):
        collection = sparse_collection_name(path, cfg["analyzer"])
        if not store.exists(collection):
            raise SystemExit(f"collection {collection} not found: run make index-sparse{hint} AN={cfg['analyzer']}")
        return SparseRetriever(make_analyzer(cfg["analyzer"]), store, collection, k)

    if cfg["mode"] == "dense":
        return dense(top_k)
    if cfg["mode"] == "sparse":
        return sparse(top_k)
    candidates = max(cfg["candidates"], top_k)
    retrievers, langs = [dense(candidates), sparse(candidates)], [None, cfg.get("sparse_langs")]
    weights = [1.0, 1.0]
    if cfg.get("entity_lists"):
        retrievers.append(EntityRetriever(matcher or entity_matcher(cfg)[0], retrievers[0], cfg["entity_k"]))
        langs.append(None)
        weights.append(cfg.get("entity_weight", 1.0))
    return HybridRetriever(retrievers, cfg["rrf_k"], top_k, weights=weights, langs=langs)
