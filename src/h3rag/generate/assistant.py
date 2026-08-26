"""The assistant: retrieval, the refusal gate, generation, a second chance — what make ask answers and make eval-answers measures.

The gate: when even the best reranker score among the sources is below
`refuse_below`, nothing retrieved is close to the question, and the model is
not asked (such a refusal costs nothing). The threshold is a number or one per
query language ({"ru": 0.1, "en": 0.02}): a question in another language than
the corpus gets lower scores from the cross-encoder. Otherwise the generator
answers from the first `k` hits and refuses by itself when they do not hold the
answer.

The second chance: after the model's refusal, the sources grow to
`second["sources"]` and the model is asked once more. The new ones are first the
hits of a search by the model's own sentence on what is missing
(`second["search"]`), then the next hits of the first ranking; a new one that
repeats a source taken before it gives its place to the next. The
first sources keep their numbers. One more search at most: a loop of searches
is not this.

The agent (h3rag.generate.agent): the model searches by itself. Its
route says which questions it answers: always, multi_hop (those the simple rule
picks; the rest take the plain path) or refusal (after the plain path's
NO_ANSWER). With `guard`, an answer of the agent that cites none of the first
`k` sources gives way to the plain one: a similar name the search brought is
not the question's.

The path of an answer is a LangGraph graph (`Assistant.graph`); each node is a
method here, and the edges are the rules above:

    START → gate ─ no source close enough ─→ END (the gate's refusal)
              ├─ route always, or multi_hop and the rule picks the question ─→ agent
              └─ else → plain ─ NO_ANSWER, route refusal ─→ agent
                          ├─── NO_ANSWER, second chance on ─→ second_chance → END
                          └─── else ─→ END
            agent ─ guard on, and the answer cites none of the first k ─→ guard → END
              └─── else ─→ END
"""
import time
from contextlib import nullcontext
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from h3rag.generate.agent import CALL_FIELDS
from h3rag.generate.answer import REFUSAL, missing
from h3rag.retrieve.dedup import dedup
from h3rag.retrieve.hybrid import query_language
from h3rag.retrieve.versions import ANY

GATED = {"ru": "В источниках нет фрагмента, достаточно близкого к вопросу.",
         "en": "The sources have no passage close enough to the question."}
ROUTES = ("always", "multi_hop", "refusal")


def part_with(retriever, attribute):
    """The wrapper inside a retriever chain that has `attribute` (None when there is none)."""
    while retriever is not None and not hasattr(retriever, attribute):
        retriever = getattr(retriever, "retriever", None)
    return retriever


def versioned_part(retriever):
    """The version wrapper inside a retriever chain (it knows the version a query was served with)."""
    return part_with(retriever, "last_version")


def widen(hits, more, size, threshold=None):
    """hits, then the hits of `more` not among them, `size` in all; with a threshold, a new one that repeats a source
    taken before it is passed over (h3rag.retrieve.dedup)."""
    seen, pool = {p["chunk_id"] for _, p in hits}, list(hits)
    for hit in more:
        if hit[1]["chunk_id"] not in seen:
            seen.add(hit[1]["chunk_id"])
            pool.append(hit)
    return (dedup(pool, size, threshold) if threshold else pool)[:size]


class AnswerState(TypedDict, total=False):
    """What the path of an answer carries from node to node."""
    question: str
    context: dict       # Assistant.retrieve's: the hits, the version, the best rerank score
    k: int              # the sources of the first answer
    plain: dict         # the plain answer, once it was asked for
    agent_answer: dict  # the agent's own answer, before the guard
    lead: dict          # the record's first call: usage, ms, cached, stop_reason, model
    result: dict        # what respond returns


class Assistant:
    def __init__(self, retriever, generator, refuse_below=None, k=None, second=None, lock=None, agent=None,
                 route=None, multi_hop=None, guard=False):
        self.retriever = retriever
        self.generator = generator
        self.refuse_below = refuse_below
        self.k = k  # the sources of the first answer; None: all the retriever brings
        self.second = second  # {"sources": 10, "search": true}: the second chance; None: off
        self.agent = agent  # h3rag.generate.agent.Agent, on the questions of `route` (ROUTES); None: off
        self.route = route if agent else None
        self.multi_hop = multi_hop  # route multi_hop: question -> whether the agent answers it
        self.guard = guard
        self.lock = lock  # held around the second chance's and the agent's searches (the service's GPU lock)
        self._versioned = versioned_part(retriever)
        self._canon = part_with(retriever, "last_analysis")  # the query rewrite, if any
        dedup_part = part_with(retriever, "last_passed")
        self._threshold = dedup_part.threshold if dedup_part else None
        self._graph = self.graph()

    @property
    def lock(self):
        return self._lock

    @lock.setter
    def lock(self, value):
        self._lock = value
        if self.agent:
            self.agent.lock = value

    def retrieve(self, question, version=None):
        """The context of a question: {"hits", "version" it was served with, "best_rerank", "retrieve_ms",
        "understood": the entities found and what the rewrite added, or None without a rewrite}."""
        started = time.perf_counter()
        hits = self.retriever.retrieve(question, version=version)
        scores = [p["rerank_score"] for _, p in hits if p.get("rerank_score") is not None]
        understood = getattr(self._canon, "last_analysis", None)
        return {"hits": hits, "version": getattr(self._versioned, "last_version", None),
                "best_rerank": max(scores) if scores else None,
                "retrieve_ms": round((time.perf_counter() - started) * 1000),
                "understood": {"entities": understood["entities"], "added": understood["added"]} if understood else None}

    def threshold(self, question):
        if isinstance(self.refuse_below, dict):
            return self.refuse_below.get(query_language(question))
        return self.refuse_below

    def gated(self, question, context):
        limit = self.threshold(question)
        return limit is not None and context["best_rerank"] is not None and context["best_rerank"] < limit

    def graph(self):
        """The compiled path of an answer: the gate, the plain answer, the agent, its guard, the second chance."""
        graph = StateGraph(AnswerState)
        for name, node in (("gate", self.gate_node), ("plain", self.plain_node), ("agent", self.agent_node),
                           ("guard", self.guard_node), ("second_chance", self.second_node)):
            graph.add_node(name, node)
        graph.add_edge(START, "gate")
        graph.add_conditional_edges("gate", self.after_gate, {"refuse": END, "agent": "agent", "plain": "plain"})
        graph.add_conditional_edges("plain", self.after_plain,
                                    {"agent": "agent", "second_chance": "second_chance", "done": END})
        graph.add_conditional_edges("agent", self.after_agent, {"guard": "guard", "done": END})
        graph.add_edge("guard", END)
        graph.add_edge("second_chance", END)
        return graph.compile()

    def respond(self, question, context, k=None):
        """The answer to a question from its context: the generator's dict over the first k hits (k: self.k), with
        "hits" (the sources its numbers refer to), "second" (the second chance, if it ran) and "agent" (if it
        answered); or the gate's refusal. usage, ms, cached, stop_reason and model are the first call's; the
        second's are in second["gen"], the agent's further ones in agent["calls"]."""
        return self._graph.invoke({"question": question, "context": context, "k": k or self.k})["result"]

    def gate_node(self, state):
        if not self.gated(state["question"], state["context"]):
            return {}
        question = state["question"]
        return {"result": {"answer": f"{REFUSAL}\n{GATED[query_language(question)]}", "refusal": True, "gated": True,
                           "citations": [], "invalid_citations": [], "quotes": [], "checkable": False, "hits": [],
                           "second": None, "agent": None, "usage": None, "ms": 0, "cached": False,
                           "stop_reason": None, "model": None}}

    def after_gate(self, state):
        if state.get("result"):
            return "refuse"
        agent = self.route == "always" or (self.route == "multi_hop" and self.multi_hop(state["question"]))
        return "agent" if agent else "plain"

    def plain_node(self, state):
        """The plain answer over the first k hits."""
        hits = state["context"]["hits"][:state["k"]]
        first = {**self.generator.answer(state["question"], hits, state["context"]["version"]), "gated": False,
                 "hits": hits, "second": None, "agent": None}
        return {"plain": first, "result": first}

    def after_plain(self, state):
        if state["plain"]["refusal"] and self.route == "refusal":
            return "agent"
        return "second_chance" if state["plain"]["refusal"] and self.second else "done"

    def agent_node(self, state):
        """The agent's answer over the first k hits and what it finds, after the plain one when there is one
        (route refusal)."""
        plain = state.get("plain")
        ans = self.agent.answer(state["question"], state["context"], state["k"])
        calls, searches = ans.pop("calls"), ans.pop("searches")
        record = {"route": self.route, "searches": searches, "calls": calls if plain else calls[1:],
                  "after": plain["answer"] if plain else None, "guarded": None}
        lead = plain or calls[0]  # the record's first call: the plain answer's, or the agent's first turn
        lead = {f: lead[f] for f in CALL_FIELDS}
        return {"agent_answer": ans, "lead": lead,
                "result": {**ans, **lead, "gated": False, "second": None, "agent": record}}

    def after_agent(self, state):
        ans = state["agent_answer"]
        kept = not self.guard or ans["refusal"] or any(n <= state["k"] for n in ans["citations"])
        return "done" if kept else "guard"

    def guard_node(self, state):
        """The plain answer in place of an agent's answer that cites none of the first k sources."""
        ans, plain, record = state["agent_answer"], state.get("plain"), dict(state["result"]["agent"])
        record["guarded"] = {"answer": ans["answer"], "citations": ans["citations"],
                             "hits": [p["chunk_id"] for _, p in ans["hits"]]}
        if plain is None:  # route always or multi_hop: the plain answer is one call more
            hits = state["context"]["hits"][:state["k"]]
            plain = {**self.generator.answer(state["question"], hits, state["context"]["version"]), "gated": False,
                     "hits": hits}
            record["calls"] = record["calls"] + [{f: plain[f] for f in CALL_FIELDS}]
        return {"result": {**plain, **state["lead"], "second": None, "agent": record}}

    def second_node(self, state):
        return {"result": self.second_chance(state["question"], state["context"], state["plain"])}

    def second_chance(self, question, context, first):
        """The answer from the wider sources after a refusal (the first answer when there is nothing new to read)."""
        started = time.perf_counter()
        query = missing(first["answer"]) if self.second.get("search") else None
        found = []
        if query:
            with self.lock or nullcontext():
                found = self.retriever.retrieve(query, version=context["version"] or ANY)
        hits = widen(first["hits"], found + context["hits"][len(first["hits"]):], self.second["sources"],
                     self._threshold)
        retrieve_ms = round((time.perf_counter() - started) * 1000)
        if len(hits) == len(first["hits"]):
            return first
        ans = self.generator.answer(question, hits, context["version"])
        return {**ans, **{f: first[f] for f in CALL_FIELDS}, "gated": False, "hits": hits,
                "second": {"query": query, "added": [p["chunk_id"] for _, p in hits[len(first["hits"]):]],
                           "retrieve_ms": retrieve_ms, "first_answer": first["answer"], "answered": not ans["refusal"],
                           "gen": {f: ans[f] for f in CALL_FIELDS}}}

    def ask(self, question, version=None):
        context = self.retrieve(question, version)
        return {**context, **self.respond(question, context)}
