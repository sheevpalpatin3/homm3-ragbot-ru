from types import SimpleNamespace

from fakes import PlainChat, message, sdk_messages
from h3rag.evaluation.answers import answer_ms, calls, summarize_answers
from h3rag.generate.agent import NO_MORE, Agent, MultiHop, search_tool
from h3rag.generate.answer import Generator
from h3rag.generate.assistant import Assistant
from h3rag.generate.llm import LLM
from h3rag.pipeline import agent_settings

TOOL = {"description": "поиск", "query": "что найти", "version": "версия"}
ANSWER = "<quotes>\n[2] «текст r2»\n[7] «текст p2»\n</quotes>\n<answer>\nЗащита 15 [2, 7].\n</answer>"
REFUSED = "<quotes>\n</quotes>\n<answer>\nNO_ANSWER\nВ источниках нет защиты.\n</answer>"


def hit(chunk_id, text=None):
    return (1.0, {"chunk_id": chunk_id, "text": text or f"текст {chunk_id} " + " ".join(chunk_id * 6), "page": 1,
                  "versions": ["SoD", "HotA"], "rerank_score": 0.5})


class ChatClient:
    """Replies with scripted turns: a text, or a list of tool inputs (a tool_use block each)."""

    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.messages = sdk_messages(self.create)

    def create(self, **request):
        self.requests.append(request)
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return message(turn, request["model"])
        content = [{"type": "tool_use", "id": f"t{len(self.requests)}{i}", "name": "search", "input": args}
                   for i, args in enumerate(turn)]
        return message(content, request["model"], "tool_use")


class Rankings:
    """A retriever with a ranking per query."""
    kind, collections, last_version = "x", [], None

    def __init__(self, by_query):
        self.by_query, self.queries = by_query, []

    def retrieve(self, query, version=None):
        self.queries.append((query, version))
        return self.by_query.get(query, [])


def assistant_over(retriever, client, route, tmp_path=None, guard=False, multi_hop=None):
    llm = LLM("m", 100, cache_dir=tmp_path, client=client)
    agent = Agent(retriever, llm, "system+agent", search_tool(TOOL), k=5, threshold=0.5)
    return Assistant(retriever, Generator(llm, "system"), k=5, agent=agent, route=route, guard=guard,
                     multi_hop=multi_hop)


def test_the_agent_searches_for_what_is_missing_and_numbers_the_new_sources_on(tmp_path):
    ranking = [hit(f"r{i}") for i in range(1, 11)]
    retriever = Rankings({"Какая защита?": ranking, "защита Костяного дракона": [hit("r2"), hit("p1"), hit("p2")]})
    client = ChatClient([[{"query": "защита Костяного дракона"}], ANSWER])
    res = assistant_over(retriever, client, "always", tmp_path).ask("Какая защита?")
    assert [p["chunk_id"] for _, p in res["hits"]] == ["r1", "r2", "r3", "r4", "r5", "p1", "p2"]
    assert res["citations"] == [2, 7] and all(q["found"] for q in res["quotes"]) and not res["refusal"]
    step = res["agent"]["searches"][0]
    assert step["added"] == ["p1", "p2"] and step["seen"] == [2] and step["version"] == "any"  # no version: none
    assert retriever.queries[1] == ("защита Костяного дракона", "any")
    first, second = client.requests
    assert "tool_choice" not in first and first["tools"][0]["name"] == "search" and first["system"] == "system+agent"
    turn, result = second["messages"][1], second["messages"][2]["content"][0]
    assert turn == {"role": "assistant", "content": [{"type": "tool_use", "id": "t10", "name": "search",
                                                      "input": {"query": "защита Костяного дракона"}}]}
    assert result["tool_use_id"] == "t10" and "уже показанные источники: [2]" in result["content"]
    assert "[6] стр. 1" in result["content"] and "[7] стр. 1" in result["content"]
    assert len(res["agent"]["calls"]) == 1 and res["agent"]["after"] is None  # the first turn is the record's gen
    replay = assistant_over(retriever, ChatClient([]), "always", tmp_path).ask("Какая защита?")
    assert replay["answer"] == res["answer"] and replay["cached"]  # the conversation read back: no call


def test_the_agent_reads_as_many_first_sources_as_the_request_asks():
    ranking = [hit(f"r{i}") for i in range(1, 11)]
    client = ChatClient(["Ответ [5]."])
    llm = LLM("m", 100, client=client)
    agent = Agent(Rankings({}), llm, "system+agent", search_tool(TOOL), k=10)
    assistant = Assistant(Rankings({}), Generator(llm, "system"), k=10, agent=agent, route="always")
    res = assistant.respond("Вопрос?", {"hits": ranking, "version": None}, 5)  # the service: k 10, a request 5
    assert len(res["hits"]) == 5 and "[6]" not in client.requests[0]["messages"][0]["content"]


def test_after_the_last_search_the_model_answers_in_words():
    ranking = [hit(f"r{i}") for i in range(1, 6)]
    retriever = Rankings({"a": [hit("a1")], "b": [hit("b1")], "c": [hit("c1")]})
    client = ChatClient([[{"query": "a", "version": "HotA"}], [{"query": "b"}, {"query": "c"}], "Ответ [1]."])
    agent = Agent(retriever, LLM("m", 100, client=client), "system", search_tool(TOOL), k=5, searches=2)
    res = agent.answer("Вопрос?", {"hits": ranking, "version": "SoD"})
    assert [(s["query"], s["version"]) for s in res["searches"]] == [("a", "HotA"), ("b", "SoD")]  # c: past the limit
    assert [p["chunk_id"] for _, p in res["hits"]][5:] == ["a1", "b1"] and len(res["calls"]) == 3
    last = client.requests[2]
    assert last["tool_choice"] == {"type": "none"} and last["messages"][-1]["content"][1]["content"] == NO_MORE
    assert res["answer"] == "Ответ [1]." and res["citations"] == [1]


def test_a_found_source_that_repeats_one_shown_is_passed_over():
    ranking = [hit(f"r{i}") for i in range(1, 6)]
    copy = hit("p1", ranking[0][1]["text"])
    client = ChatClient([[{"query": "x"}], REFUSED])
    agent = Agent(Rankings({"x": [copy]}), LLM("m", 100, client=client), "system", search_tool(TOOL), k=5,
                  threshold=0.5)
    res = agent.answer("Вопрос?", {"hits": ranking, "version": None})
    assert res["searches"][0]["added"] == [] and "Новых источников нет." in client.requests[1]["messages"][2]["content"][0]["content"]
    assert res["refusal"] and len(res["hits"]) == 5


def test_the_route_says_which_questions_the_agent_answers():
    ranking = [hit(f"r{i}") for i in range(1, 6)]
    rule = MultiHop([r"на котор\w+ специализируется"])
    retriever = Rankings({"Какая скорость у существ, на которых специализируется Эдрик?": ranking,
                          "Сколько здоровья у Архангела?": ranking})
    client = ChatClient(["Скорость 7 [1].", "Здоровье 250 [1]."])
    assistant = assistant_over(retriever, client, "multi_hop", multi_hop=rule)
    hop = assistant.ask("Какая скорость у существ, на которых специализируется Эдрик?")
    plain = assistant.ask("Сколько здоровья у Архангела?")
    assert hop["agent"] and "tools" in client.requests[0] and plain["agent"] is None and "tools" not in client.requests[1]
    client = ChatClient([REFUSED, [{"query": "Самурай"}], REFUSED])  # route refusal: the agent after the plain NO_ANSWER
    res = assistant_over(Rankings({"Кто такой Самурай?": ranking}), client, "refusal").ask("Кто такой Самурай?")
    assert res["refusal"] and res["agent"]["after"].startswith("NO_ANSWER") and len(res["agent"]["calls"]) == 2
    assert "tools" not in client.requests[0] and res["usage"]["output_tokens"] == 20


def test_the_guard_keeps_the_plain_answer_when_the_agent_cites_only_what_it_found():
    ranking = [hit(f"r{i}") for i in range(1, 6)]
    found = {"Дракон хаоса": [hit("p1")]}
    substituted = "<quotes>\n[6] «текст p1»\n</quotes>\n<answer>У Гидры хаоса 250 здоровья [6].</answer>"
    client = ChatClient([REFUSED, [{"query": "Дракон хаоса"}], substituted])
    res = assistant_over(Rankings({"Сколько здоровья у Дракона хаоса?": ranking, **found}), client, "refusal",
                         guard=True).ask("Сколько здоровья у Дракона хаоса?")
    assert res["refusal"] and res["agent"]["guarded"]["citations"] == [6] and len(res["hits"]) == 5
    client = ChatClient([[{"query": "Дракон хаоса"}], substituted, REFUSED])  # route always: the plain answer is one call more
    res = assistant_over(Rankings({"Сколько здоровья у Дракона хаоса?": ranking, **found}), client, "always",
                         guard=True).ask("Сколько здоровья у Дракона хаоса?")
    assert res["refusal"] and res["agent"]["guarded"] and len(res["agent"]["calls"]) == 2
    assert "tools" not in client.requests[2]
    client = ChatClient([[{"query": "Дракон хаоса"}], ANSWER.replace("[7]", "[6]").replace("p2", "p1")])
    kept = assistant_over(Rankings({"Сколько здоровья у Дракона хаоса?": ranking, **found}), client, "always",
                          guard=True).ask("Сколько здоровья у Дракона хаоса?")
    assert not kept["refusal"] and kept["agent"]["guarded"] is None  # [2] is a first source: the answer stands


def test_the_agent_is_off_unless_configured_or_asked():
    cfg = {"route": "off", "guard": False, "searches": 3}
    assert agent_settings(cfg) is None and agent_settings({**cfg, "route": False}) is None  # YAML's bare off
    assert agent_settings(cfg, "refusal") == {**cfg, "route": "refusal", "guard": False}
    assert agent_settings({**cfg, "route": "always"}, "off") is None
    assert agent_settings({**cfg, "route": "always"}, guard=True)["guard"]


def test_the_agent_s_calls_and_searches_count_in_the_answer_s_time_and_cost():
    gen = {"usage": {"input_tokens": 1000, "output_tokens": 100}, "ms": 2000, "cached": False}
    r = {"qid": "q1", "lang": "ru", "category": "multi_hop", "refusal": False, "gated": False, "retrieve_ms": 500,
         "gen": gen, "judge": None, "quotes": [], "citations": [1], "invalid_citations": [], "checkable": True,
         "cited_relevant": None, "context_relevant": None,
         "agent": {"route": "always", "searches": [{"retrieve_ms": 300}], "calls": [dict(gen, ms=3000)],
                   "after": None, "guarded": None}}
    assert len(calls(r)) == 2 and answer_ms(r) == 2000 + 3000 + 300
    s = summarize_answers([r], {"input": 2.0, "output": 10.0})
    assert s["answerable"]["agent_ran"] == 1 and s["answerable"]["searches"] == 1
    assert s["timing"]["cost_per_answer"] == 0.006 and s["timing"]["searched_share"] == 1.0


def test_the_version_cut_is_switched_for_the_generator_and_the_agent_together(monkeypatch):
    import h3rag.pipeline as pipeline
    monkeypatch.setattr(pipeline, "make_retriever", lambda *args, **options: Rankings({}))
    on = pipeline.make_assistant(agent="always")
    off = pipeline.make_assistant(agent="always", versions={"cut": False})  # answer_run --no-version-cut
    assert on.generator.cut_versions and on.agent.cut_versions
    assert not off.generator.cut_versions and not off.agent.cut_versions  # the judge reads what the agent read


def test_the_agent_runs_over_a_chat_model_of_another_provider(tmp_path):
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    first = [hit(f"r{i}") for i in range(1, 6)]
    retriever = Rankings({"вопрос": first, "защита Аспида": [first[0], hit("p1"), hit("p2")]})

    def ask(turns):
        chat = PlainChat(turns=list(turns), seen=[])
        llm = LLM("some-model", 100, cache_dir=tmp_path, provider="plain", chat_model=chat)
        agent = Agent(retriever, llm, "system+agent", search_tool(TOOL), k=5, searches=1, threshold=0.5)
        return chat, llm, Assistant(retriever, Generator(llm, "system"), k=5, agent=agent, route="always").ask("вопрос")

    chat, llm, res = ask([[{"query": "защита Аспида"}], ANSWER])
    assert res["answer"] == "Защита 15 [2, 7]." and res["citations"] == [2, 7] and len(res["hits"]) == 7
    assert res["agent"]["searches"][0]["added"] == ["p1", "p2"] and not res["cached"]
    # the model got plain LangChain messages and the tool; after the last search it has to answer in words
    assert [type(m) for m in chat.seen[1]["messages"]] == [SystemMessage, HumanMessage, AIMessage, ToolMessage]
    assert chat.seen[1]["messages"][2].tool_calls[0]["args"] == {"query": "защита Аспида"}
    assert "[6]" in chat.seen[1]["messages"][3].content and chat.seen[0]["tools"][0]["name"] == "search"
    assert chat.seen[0]["tool_choice"] is None and chat.seen[1]["tool_choice"] == "none"
    # its counts in the names the runs record: LangChain's input holds the cache, ours does not
    assert res["usage"] == {"input_tokens": 100, "output_tokens": 20, "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 30}
    assert res["stop_reason"] == "tool_use" and res["agent"]["calls"][0]["stop_reason"] == "end_turn"
    again, _, cached = ask([])  # the whole conversation is in the cache: no turn is asked
    assert cached["answer"] == res["answer"] and cached["cached"] and not again.seen
    # the cache does not mix providers: the same request to the default one has another key
    assert llm.key("s", "u") != LLM("some-model", 100).key("s", "u")
