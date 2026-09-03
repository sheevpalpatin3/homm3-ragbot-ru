"""The HTTP API and the web page (make api): what make ask does, behind FastAPI.

    GET  /          the page: questions, answers with citations, sources
    GET  /config    what the page needs to know: the examples, is a code required, answers left today
    POST /ask       {"question": "...", "version": "SoD" | "HotA" | "any" | null, "top_k": 5}
    POST /search    the same body: the sources only, no model call
    POST /feedback  {"ask_id": "...", "rating": "up" | "down", "comment": "..."}
    GET  /health    Qdrant, the collections, the models, the warm-up

`version`: null takes the version the question names, if any; "any" asks for no
version (no filter). With H3RAG_ACCESS_CODE set, /ask, /search and /feedback
want it in the X-Access-Code header; the limits on answers and searches are in
guard.py. Asks and ratings go to the journal (journal.py).

What a visitor waits for (settings in configs/api.yaml):
- the assistant (embedder, BM25, entity matcher, reranker) is built once at
  start and searched a couple of times before the first visitor comes;
- the page asks /search, then /ask with the same body: /ask takes the context
  /search found, the search is not run twice;
- answers are cached on disk by the whole request (the question and its
  sources), and the page's examples are answered in advance, in the background;
- the GPU steps run one request at a time (a lock); the model's calls do not
  hold it, at most `llm.concurrency` of them go out at once, and a hung one
  ends after `llm.timeout` seconds and one more try.

An answer comes with its quotes, the phrases of the sources it rests on (the
page shows them over the [n] links). When the second chance is on
(configs/models.yaml; off by default), a refusal searches again under the
same lock and asks the model once more, and `sources` then holds every source
of the answer. When the agent is on (configs/agent.yaml route), the
model searches by itself under the same lock: `searches` lists its queries and
`sources` holds what they brought, numbered on after the first ones.
"""
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import unquote

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the local models are on disk since make index

from fastapi import Depends, FastAPI, Header, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from h3rag.api.guard import Guard, client_of  # noqa: E402
from h3rag.api.journal import Journal  # noqa: E402
from h3rag.config import load_config  # noqa: E402
from h3rag.generate.answer import REFUSAL_RE, source_label  # noqa: E402
from h3rag.generate.llm import DEFAULT_PROVIDER, has_credentials  # noqa: E402
from h3rag.pipeline import MODELS_CONFIG, RETRIEVAL_CONFIG, make_assistant  # noqa: E402

API_CONFIG = "configs/api.yaml"
STATIC = Path(__file__).parent / "static"
log = logging.getLogger("uvicorn.error")  # uvicorn's own log: shown by make api and in the container's
MAX_K = 10  # the assistant brings this many sources; a request asks for at most as many
LIMIT_TEXT = {"minute": "Слишком много вопросов подряд: подождите минуту.",
              "day": "На сегодня лимит ответов исчерпан: возвращайтесь завтра."}


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    version: Literal["SoD", "HotA", "any"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=MAX_K)


class Source(BaseModel):
    n: int
    chunk_id: str
    label: str
    page: int | None
    url: str | None
    versions: list[str]
    rerank_score: float | None
    text: str


class Found(BaseModel):
    question: str
    version: str | None
    sources: list[Source]
    retrieve_ms: int


class Quote(BaseModel):
    n: int  # the source it is from
    text: str
    found: bool  # its words stand in the source in this order (h3rag.generate.answer.quoted)


class Answer(Found):
    ask_id: str
    answer: str
    refusal: bool
    citations: list[int]
    quotes: list[Quote]
    second_chance: bool  # the answer came after a refusal, from more sources (`sources` holds them all)
    searches: list[str]  # the model's own searches, in order (the agent; `sources` holds what they found)
    model: str | None
    generate_ms: int  # what the visitor waited for the answer, not the model's own time
    cached: bool


class Feedback(BaseModel):
    ask_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=500)


class UTF8JSONResponse(JSONResponse):
    # JSON is UTF-8 anyway, but Windows PowerShell 5.1 reads a body without a charset as Latin-1
    media_type = "application/json; charset=utf-8"


class Recent:
    """What /search found, kept a while for the /ask that follows it with the same body."""

    def __init__(self, ttl_s, size=256, clock=time.monotonic):
        self.ttl_s, self.size, self.clock = ttl_s, size, clock
        self.items = {}
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            found = self.items.get(key)
            if found and self.clock() - found[0] < self.ttl_s:
                return found[1]
            self.items.pop(key, None)
            return None

    def put(self, key, value):
        with self.lock:
            if len(self.items) >= self.size:
                del self.items[min(self.items, key=lambda k: self.items[k][0])]
            self.items[key] = (self.clock(), value)


state = {}
gpu = threading.Lock()


def warm_up(assistant, questions):
    """Search a few times before the first visitor: the first search of a process pays for the start of CUDA."""
    started = time.perf_counter()
    with gpu:
        for question in questions:
            assistant.retrieve(question, None)
    return round((time.perf_counter() - started) * 1000)


def has_key():
    """Whether the environment holds a key of the generator's provider (configs/models.yaml)."""
    return has_credentials(load_config(MODELS_CONFIG)["generator"].get("provider") or DEFAULT_PROVIDER)


def prewarm(progress, examples):
    """Answer the page's examples into the answer cache, the way /search and /ask would."""
    for question in examples:
        if progress["state"] != "running":
            return
        try:
            query = Query(question=question)
            state["assistant"].respond(query.question, context_of(query), state["top_k"])
            progress["done"] += 1
        except Exception:  # the proxy down: the example is answered on its first click instead
            progress["failed"] += 1
    progress["state"] = "failed" if progress["failed"] else "done"


@asynccontextmanager
async def lifespan(app):
    cfg = load_config(API_CONFIG)
    cache = os.environ.get("H3RAG_ANSWER_CACHE", cfg.get("answer_cache") or "")
    state["cfg"] = cfg
    state["answer_cache"] = cache or None
    state["assistant"] = make_assistant(top_k=MAX_K, cache_dir=state["answer_cache"], llm_options=cfg.get("llm"))
    state["assistant"].lock = gpu  # the second chance searches again
    state["top_k"] = load_config(RETRIEVAL_CONFIG)["top_k"]
    state["guard"] = Guard.from_env()
    state["journal"] = Journal.from_env()
    state["source_chars"] = int(os.environ.get("H3RAG_SOURCE_CHARS") or 0)  # 0: the whole fragment
    state["contexts"] = Recent(cfg.get("context_ttl_s", 120))
    state["warmup_ms"] = warm_up(state["assistant"], cfg.get("warmup") or [])
    progress = {"state": "off", "done": 0, "failed": 0, "total": 0}
    state["prewarm"] = progress
    if (cfg.get("prewarm_examples") and os.environ.get("H3RAG_PREWARM", "1") != "0" and state["answer_cache"]
            and has_key()):
        progress.update(state="running", total=len(cfg.get("examples") or []))
        threading.Thread(target=prewarm, args=(progress, cfg.get("examples") or []), daemon=True).start()
    yield
    progress["state"] = "stopped" if progress["state"] == "running" else progress["state"]
    state.clear()


app = FastAPI(title="h3rag", summary="Heroes III (SoD, HotA) mechanics: retrieval and grounded answers",
              lifespan=lifespan, default_response_class=UTF8JSONResponse)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def access(x_access_code: str | None = Header(default=None)):
    # the page percent-encodes the code: a header carries no Cyrillic, a code may
    if not state["guard"].admits(unquote(x_access_code) if x_access_code is not None else None):
        raise HTTPException(status_code=401, detail="Нужен верный код доступа.")


def limit(kind, request):
    refused = state["guard"].take(kind, client_of(request))
    if refused:
        raise HTTPException(status_code=429, detail=LIMIT_TEXT[refused])


def clip(text):
    limit_chars = state["source_chars"]
    return text if not limit_chars or len(text) <= limit_chars else text[:limit_chars].rstrip() + "…"


def sources(hits):
    return [Source(n=i, chunk_id=p["chunk_id"], label=source_label(p), page=p.get("page"), url=p.get("url"),
                   versions=p.get("versions") or [], rerank_score=p.get("rerank_score"), text=clip(p["text"]))
            for i, (_, p) in enumerate(hits, 1)]


def context_of(query):
    """The context of a query: the one /search just found for the same body, else a new search. It keeps all
    MAX_K hits: the answer reads the first top_k, and its second chance the next ones too."""
    key = (query.question, query.version, query.top_k or state["top_k"])
    context = state["contexts"].get(key)
    if context is None:
        with gpu:
            context = state["assistant"].retrieve(query.question, query.version)
        state["contexts"].put(key, context)
    return context


def model_trouble(error):
    """What the page says when the model does not answer: the kind of trouble, not a stack trace."""
    kinds = " ".join(cls.__name__ for cls in type(error).__mro__)  # by name: every provider has its own classes
    if "Timeout" in kinds:
        return (f"Модель не ответила за {state['cfg']['llm']['timeout']} с, и со второй попытки тоже. "
                "Попробуйте ещё раз чуть позже.")
    if "RateLimit" in kinds:
        return "Модель сейчас перегружена: попробуйте через минуту."
    if "Connection" in kinds:
        return "Нет связи с моделью: попробуйте позже."
    return f"Модель недоступна: {type(error).__name__}."


@app.get("/health")
def health():
    assistant = state["assistant"]
    return {"status": "ok", "retriever": assistant.retriever.kind, "collections": assistant.retriever.collections,
            "generator": assistant.generator.llm.model, "llm_key": has_key(),
            "answer_cache": bool(state["answer_cache"]), "warmup_ms": state["warmup_ms"],
            "prewarm": dict(state["prewarm"])}


@app.get("/config")
def config():
    guard = state["guard"]
    return {"access_required": bool(guard.access_code), "asks_left": guard.asks_left(),
            "asks_per_minute": guard.limits["ask"], "examples": state["cfg"].get("examples") or []}


@app.post("/search", response_model=Found, dependencies=[Depends(access)])
def search(query: Query, request: Request):
    limit("search", request)
    context = context_of(query)
    return Found(question=query.question, version=context["version"],
                 sources=sources(context["hits"][:query.top_k or state["top_k"]]), retrieve_ms=context["retrieve_ms"])


@app.post("/ask", response_model=Answer, dependencies=[Depends(access)])
def ask(query: Query, request: Request):
    limit("ask", request)
    context = context_of(query)
    top_k = query.top_k or state["top_k"]
    started = time.perf_counter()
    try:
        res = state["assistant"].respond(query.question, context, top_k)
    except Exception as e:  # no key, the proxy down: say what failed, not a stack trace
        # the visitor gets one line; the log gets the trace, so a bug of ours is not taken for the model's trouble
        log.exception("no answer to %r: %s", query.question, type(e).__name__)
        state["guard"].refund()  # an answer that never came is not one of the day's
        raise HTTPException(status_code=503, detail=model_trouble(e)) from None
    answer_ms = round((time.perf_counter() - started) * 1000)
    second, agent = res.get("second"), res.get("agent")
    cached = (bool(res.get("cached")) and not (second and not second["gen"]["cached"])
              and not (agent and not all(call["cached"] for call in agent["calls"])))
    if cached:
        state["guard"].refund()  # the daily limit counts answers that cost money
    text = REFUSAL_RE.sub("", res["answer"].strip(), count=1).strip() if res["refusal"] else res["answer"].strip()
    hits = res.get("hits") or context["hits"][:top_k]
    ask_id = uuid.uuid4().hex
    state["journal"].write("asks", {
        "ask_id": ask_id, "question": query.question, "asked_version": query.version,
        "version": context["version"], "refusal": res["refusal"], "citations": res["citations"],
        "sources": [p["chunk_id"] for _, p in hits], "answer": text, "cached": cached,
        "quotes": res.get("quotes") or [],
        "second": {"query": second["query"], "answered": second["answered"]} if second else None,
        "agent": {"route": agent["route"], "searches": [step["query"] for step in agent["searches"]],
                  "calls": len(agent["calls"]) + 1} if agent else None,  # the record's own call leads
        "understood": context.get("understood"),  # entities found, names added: an empty list feeds the slang list
        "retrieve_ms": context["retrieve_ms"], "generate_ms": res["ms"], "answer_ms": answer_ms})
    return Answer(question=query.question, version=context["version"], sources=sources(hits),
                  retrieve_ms=context["retrieve_ms"], ask_id=ask_id, answer=text, refusal=res["refusal"],
                  citations=res["citations"], quotes=res.get("quotes") or [], second_chance=bool(second),
                  searches=[step["query"] for step in agent["searches"]] if agent else [], model=res["model"],
                  generate_ms=answer_ms, cached=cached)


@app.post("/feedback", dependencies=[Depends(access)])
def feedback(item: Feedback):
    state["journal"].write("feedback", item.model_dump())
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(STATIC / "index.html")
