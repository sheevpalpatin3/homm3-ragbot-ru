"""The agent — the model searches the corpus itself before it answers.

It starts where the plain path does: the question with the first `k` sources of
its own search, in the same user message (h3rag.generate.answer). With them goes
a tool, search(query, version), for what the sources lack: most often the
second link of a chain, the creature a hero's specialty names or the town where
a creature is hired. A search brings the sources it ranks first that the model
has not read, `per_search` at most; a new one that repeats a source already
shown is passed over. They are numbered on from the last, [6], [7],
…, and the model is told which of the found ones it has read already. After
`searches` searches it answers in words. The answer is in the plain path's
format and is read the same way (quotes, citations, NO_ANSWER), over all the
sources shown.

The loop is a LangGraph graph of two nodes over a state that holds the
conversation as LangChain messages:

    START → model ─ the reply calls the tool ─→ search → model → …
              └─── it answers in words ───→ END

`model` is one turn of the conversation (h3rag.generate.llm: a LangChain chat
model behind the disk cache); `search` runs every search the reply asked for and puts
a ToolMessage with its sources after it.

The version of a search is the one the model names, else the question's, else
none. A search runs under `lock` (the service's GPU lock), as the second chance's did.
"""
import re
import time
from contextlib import nullcontext
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from h3rag.generate.answer import context_text, read_reply, user_message
from h3rag.retrieve.dedup import Taken
from h3rag.retrieve.versions import ANY

VERSIONS = ("SoD", "HotA", ANY)
CALL_FIELDS = ("usage", "ms", "cached", "stop_reason", "model")
ANSWER_NOW = {"type": "none"}  # tool_choice of the turn after the last search
NO_MORE = "Поисков больше нет: ответь по уже найденным источникам."


def search_tool(cfg):
    """The tool as the model sees it, from configs/agent.yaml `tool`."""
    return {"name": "search", "description": cfg["description"].strip(),
            "input_schema": {"type": "object", "required": ["query"], "properties": {
                "query": {"type": "string", "description": cfg["query"].strip()},
                "version": {"type": "string", "enum": list(VERSIONS), "description": cfg["version"].strip()}}}}


class MultiHop:
    """The simple rule of route multi_hop: a question that names its subject through another one ("the creatures
    a hero specializes in") matches one of the patterns."""

    def __init__(self, patterns):
        self.patterns = [re.compile(p, re.IGNORECASE) for p in patterns or []]

    def __call__(self, question):
        return any(p.search(question) for p in self.patterns)


class AgentState(TypedDict):
    """What the loop carries from node to node."""
    messages: Annotated[list[AnyMessage], add_messages]  # the conversation: the question with the first sources, then
    #                                                      the model's turns and the searches' results
    hits: list       # the sources shown so far: a citation [n] is hits[n - 1]
    searches: list   # the searches made: [{"query", "version", "added", "seen", "retrieve_ms"}]
    calls: list      # each turn's usage, ms, cached, stop_reason and model
    version: str | None  # the version the question was served with
    reply: dict | None   # the last turn as h3rag.generate.llm gave it


class Agent:
    def __init__(self, retriever, llm, system_prompt, tool, k=5, searches=3, per_search=5, threshold=None,
                 cut_versions=False, lock=None):
        self.retriever = retriever
        self.llm = llm
        self.system_prompt = system_prompt
        self.tool = tool
        self.k, self.searches, self.per_search = k, searches, per_search
        self.threshold = threshold  # a new source this much inside one shown is passed over; None: off
        self.cut_versions = cut_versions
        self.lock = lock
        self._graph = self.graph()

    def graph(self):
        """The compiled loop: model, then search and model again while the reply calls the tool."""
        graph = StateGraph(AgentState)
        graph.add_node("model", self.model_turn)
        graph.add_node("search", self.search_turn)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", self.next_step, {"search": "search", "answer": END})
        graph.add_edge("search", "model")
        return graph.compile()

    def model_turn(self, state):
        """One turn of the model over the conversation; after the last search it has to answer in words."""
        res = self.llm.chat(self.system_prompt, state["messages"], [self.tool],
                            ANSWER_NOW if len(state["searches"]) >= self.searches else None)
        return {"messages": [self.llm.reply_message(res)], "reply": res,
                "calls": state["calls"] + [{f: res[f] for f in CALL_FIELDS}]}

    def next_step(self, state):
        """search while the reply calls the tool; a turn per search, the answer, and one should the model ask
        past them: then the last reply stands."""
        asked = state["messages"][-1].tool_calls and state["reply"]["stop_reason"] == "tool_use"
        return "search" if asked and len(state["calls"]) < self.searches + 2 else "answer"

    def search_turn(self, state):
        """Every search the reply asked for, a ToolMessage each: the new sources, numbered on from the last."""
        hits, searches, results = list(state["hits"]), list(state["searches"]), []
        cut = state["version"] if self.cut_versions else None
        for call in state["messages"][-1].tool_calls:
            text = NO_MORE
            if len(searches) < self.searches:
                step, new = self.search(call["args"] or {}, hits, state["version"])
                text = self.result(step, new, len(hits) + 1, cut)
                searches.append(step)
                hits += new
            results.append(ToolMessage(content=text, tool_call_id=call["id"]))
        return {"messages": results, "hits": hits, "searches": searches}

    def answer(self, question, context, k=None):
        """The generator's dict over all the sources shown ("hits": the first k of the context, self.k by default,
        then what the searches found), with "searches": [{"query", "version", "added", "seen", "retrieve_ms"}]
        and "calls": each turn's usage, ms, cached, stop_reason and model."""
        version = context["version"]
        hits = list(context["hits"][:k or self.k])
        state = self._graph.invoke({
            "messages": [HumanMessage(user_message(question, hits, version, self.cut_versions))],
            "hits": hits, "searches": [], "calls": [], "version": version, "reply": None})
        out = read_reply(state["reply"], state["hits"], version if self.cut_versions else None)
        out.pop("content", None)
        return {**out, "hits": state["hits"], "searches": state["searches"], "calls": state["calls"]}

    def search(self, request, hits, version):
        """(the step's record, the new sources) of one search the model asked for."""
        query = str(request.get("query") or "").strip()
        served = request.get("version") if request.get("version") in VERSIONS else version or ANY
        started = time.perf_counter()
        ranking = []
        if query:
            with self.lock or nullcontext():
                ranking = self.retriever.retrieve(query, version=served)
        shown = {payload["chunk_id"]: n for n, (_, payload) in enumerate(hits, 1)}
        seen = sorted({shown[p["chunk_id"]] for _, p in ranking[:self.per_search] if p["chunk_id"] in shown})
        taken = Taken(self.threshold, [payload["text"] for _, payload in hits]) if self.threshold else None
        new = []
        for hit in ranking:
            if len(new) == self.per_search:
                break
            if hit[1]["chunk_id"] in shown or (taken and not taken.take(hit[1]["text"])):
                continue
            new.append(hit)
            shown[hit[1]["chunk_id"]] = 0
        step = {"query": query, "version": served, "added": [p["chunk_id"] for _, p in new], "seen": seen,
                "retrieve_ms": round((time.perf_counter() - started) * 1000)}
        return step, new

    @staticmethod
    def result(step, new, start, cut):
        """What a search returns to the model: the sources it found that were shown already, and the new ones."""
        lines = [f"Поиск «{step['query']}», версия: {step['version']}."]
        if step["seen"]:
            lines.append("Нашлись и уже показанные источники: " + ", ".join(f"[{n}]" for n in step["seen"]) + ".")
        lines.append(f"Новые источники:\n\n{context_text(new, cut, start)}" if new else "Новых источников нет.")
        return "\n".join(lines)
