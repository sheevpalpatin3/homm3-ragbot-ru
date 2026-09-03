import json
import socket
import threading
import time
from types import SimpleNamespace
from urllib.parse import quote

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import h3rag.api.app as api  # noqa: E402
from fakes import message, sdk_messages  # noqa: E402
import h3rag.api.guard as guard_module  # noqa: E402
from h3rag.api.guard import Guard, client_of  # noqa: E402
from h3rag.api.journal import summary  # noqa: E402
from h3rag.config import load_config  # noqa: E402
from h3rag.generate.answer import Generator  # noqa: E402
from h3rag.generate.assistant import Assistant  # noqa: E402
from h3rag.generate.llm import LLM  # noqa: E402

HITS = [(0.03, {"chunk_id": "card:creature:archangel", "text": "Архангел: здоровье 250. " * 10, "page": 169,
                "versions": ["SoD", "HotA"], "rerank_score": 0.98}),
        (0.02, {"chunk_id": "hota_doc:ru:x#p0", "text": "[HotA] …", "doc_id": "hota_doc:ru:x", "title": "Существа",
                "url": "https://h3hota.com/ru/documentation#x", "versions": ["HotA"], "rerank_score": 0.10})]
WARMUP = load_config(api.API_CONFIG)["warmup"]
EXAMPLES = load_config(api.API_CONFIG)["examples"]


class FakeAssistant:
    retriever = SimpleNamespace(kind="hybrid:x>rerank:y", collections=["c"])
    generator = SimpleNamespace(llm=SimpleNamespace(model="claude-sonnet-5"))

    def __init__(self, fail=False):
        self.fail, self.asked, self.questions = fail, [], []

    def retrieve(self, question, version=None):
        self.asked.append(version)
        self.questions.append(question)
        return {"hits": HITS, "version": "SoD" if version is None and "SoD" in question else version,
                "best_rerank": 0.98, "retrieve_ms": 12}

    def respond(self, question, context, k=None):
        if self.fail:
            raise RuntimeError("no key")
        return {"answer": "У Архангела 250 здоровья [1].", "refusal": False, "citations": [1], "model": "m", "ms": 900,
                "hits": context["hits"][:k], "second": None,
                "quotes": [{"n": 1, "text": "Архангел: здоровье 250", "found": True},
                           {"n": 2, "text": "пересказ", "found": False}]}


class FakeRetriever:
    kind, collections = "fake", ["c"]

    def __init__(self):
        self.calls = 0

    def retrieve(self, question, version=None):
        self.calls += 1
        return HITS


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.messages = sdk_messages(self.create)

    def create(self, **request):
        self.calls += 1
        return message("Здоровье 250 [1].", request["model"])


def real_assistant(cache_dir, client=None, **llm_options):
    """The real assistant and generator over a fake retriever and, unless given none, a fake model client."""
    llm = LLM("claude-sonnet-5", 100, "low", cache_dir=cache_dir, client=client, **llm_options)
    return Assistant(FakeRetriever(), Generator(llm, "system"))


@pytest.fixture
def make_client(monkeypatch, tmp_path):
    def make(fake=None, **env):
        for name in ("H3RAG_ACCESS_CODE", "H3RAG_ASKS_PER_MIN", "H3RAG_DAILY_ASKS", "H3RAG_SOURCE_CHARS"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("H3RAG_JOURNAL", str(tmp_path / "journal"))
        monkeypatch.setenv("H3RAG_ANSWER_CACHE", str(tmp_path / "answers"))
        monkeypatch.setenv("H3RAG_PREWARM", "0")
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        fake = fake or FakeAssistant()
        monkeypatch.setattr(api, "make_assistant", lambda **options: fake)
        return TestClient(api.app), fake
    return make


def test_ask_returns_the_answer_with_its_numbered_sources(make_client):
    client, fake = make_client()
    with client as c:
        data = c.post("/ask", json={"question": "Сколько здоровья у Архангела в SoD?"}).json()
        assert data["answer"] == "У Архангела 250 здоровья [1]." and data["citations"] == [1]
        assert data["version"] == "SoD" and len(data["ask_id"]) == 32 and data["cached"] is False
        assert data["quotes"][0] == {"n": 1, "text": "Архангел: здоровье 250", "found": True}  # shown over [1]
        assert not data["quotes"][1]["found"] and data["second_chance"] is False and data["searches"] == []
        assert data["sources"][0]["label"] == "стр. 169" and data["sources"][1]["url"].startswith("https://h3hota.com")
        assert len(c.post("/ask", json={"question": "q", "top_k": 1}).json()["sources"]) == 1
        c.post("/search", json={"question": "Как работает удача?", "version": "HotA"})
        assert fake.asked[-1] == "HotA"
        assert c.post("/search", json={"question": "q", "version": "Heroes 5"}).status_code == 422
        assert c.post("/search", json={"question": ""}).status_code == 422
        assert "h3rag" in c.get("/").text and c.get("/static/app.js").status_code == 200
        assert c.get("/config").headers["content-type"] == "application/json; charset=utf-8"  # PowerShell 5.1
        assert c.post("/search", json={"question": ""}).headers["content-type"].startswith("application/json")


def test_the_service_searches_before_the_first_visitor(make_client):
    client, fake = make_client()
    with client as c:
        assert fake.questions == WARMUP  # at start, before any request
        health = c.get("/health").json()
        assert health["warmup_ms"] >= 0 and health["prewarm"]["state"] == "off" and health["answer_cache"]
        assert c.get("/config").json()["examples"] == EXAMPLES


def test_ask_takes_the_context_search_found_for_the_same_body(make_client):
    client, fake = make_client()
    with client as c:
        body = {"question": "Какой прирост у Грифонов?", "version": None}
        c.post("/search", json=body)
        c.post("/ask", json=body)
        assert fake.questions.count(body["question"]) == 1  # the page's two calls, one search
        c.post("/ask", json={**body, "top_k": 3})  # another body is another search
        c.post("/ask", json={**body, "version": "HotA"})
        assert fake.questions.count(body["question"]) == 3


def test_a_found_context_is_kept_for_a_while_only():
    now = [0.0]
    recent = api.Recent(ttl_s=10, size=2, clock=lambda: now[0])
    recent.put("a", 1)
    now[0] = 5.0
    assert recent.get("a") == 1
    now[0] = 11.0
    assert recent.get("a") is None
    recent.put("b", 2), recent.put("c", 3), recent.put("d", 4)  # the oldest goes when it is full
    assert recent.get("b") is None and recent.get("d") == 4


class ReplyClient(FakeClient):
    """A model that replies with these texts in turn."""

    def __init__(self, *texts):
        super().__init__()
        self.texts = list(texts)

    def create(self, **request):
        resp = super().create(**request)
        resp.content[0].text = self.texts[min(self.calls, len(self.texts)) - 1]
        return resp


class SentenceRetriever(FakeRetriever):
    """The question finds HITS; the model's sentence on what is missing finds one more source."""

    def retrieve(self, question, version=None):
        self.calls += 1
        if question.startswith("В источниках"):
            return [(0.01, {"chunk_id": "card:building:x", "text": "Жилище 7 уровня: 5000 золота", "page": 99,
                            "versions": ["HotA"], "rerank_score": 0.5})]
        return HITS


def test_a_refusal_gets_its_second_chance_in_the_service(make_client, tmp_path):
    model = ReplyClient("<quotes>\n</quotes>\n<answer>NO_ANSWER\nВ источниках нет цены жилища.</answer>",
                        "<quotes>\n[3] «Жилище 7 уровня: 5000 золота»\n</quotes>\n<answer>5000 золота [3].</answer>")
    llm = LLM("claude-sonnet-5", 100, "low", cache_dir=tmp_path / "answers", client=model)
    assistant = Assistant(SentenceRetriever(), Generator(llm, "system"), second={"sources": 10, "search": True})
    client, _ = make_client(assistant)
    with client as c:
        data = c.post("/ask", json={"question": "Сколько стоит жилище 7 уровня?"}).json()
        assert data["answer"] == "5000 золота [3]." and not data["refusal"] and data["second_chance"]
        assert [s["chunk_id"] for s in data["sources"]] == [h[1]["chunk_id"] for h in HITS] + ["card:building:x"]
        assert data["quotes"] == [{"n": 3, "text": "Жилище 7 уровня: 5000 золота", "found": True}]
        assert model.calls == 2 and assistant.lock is api.gpu
    asks = [json.loads(line) for line in (tmp_path / "journal" / "asks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert asks[0]["second"] == {"query": "В источниках нет цены жилища.", "answered": True}


class ToolClient(FakeClient):
    """A model that searches once (a tool_use turn), then answers with this text."""

    def __init__(self, query, text):
        super().__init__()
        self.query, self.text = query, text

    def create(self, **request):
        self.calls += 1
        if self.calls == 1:
            search = {"type": "tool_use", "id": "t1", "name": "search", "input": {"query": self.query}}
            return message([search], request["model"], "tool_use")
        return message(self.text, request["model"])


def test_the_agent_searches_in_the_service_and_its_answer_is_cached_whole(make_client, tmp_path):
    from h3rag.generate.agent import Agent, search_tool
    model = ToolClient("В источниках цена жилища",
                       "<quotes>\n[3] «Жилище 7 уровня: 5000 золота»\n</quotes>\n<answer>5000 золота [3].</answer>")
    llm = LLM("claude-sonnet-5", 100, "low", cache_dir=tmp_path / "answers", client=model)
    retriever = SentenceRetriever()
    agent = Agent(retriever, llm, "system+agent", search_tool({"description": "d", "query": "q", "version": "v"}), k=5)
    assistant = Assistant(retriever, Generator(llm, "system"), agent=agent, route="always")
    client, _ = make_client(assistant, H3RAG_DAILY_ASKS="2")
    with client as c:
        data = c.post("/ask", json={"question": "Сколько стоит жилище 7 уровня?"}).json()
        assert data["answer"] == "5000 золота [3]." and data["searches"] == ["В источниках цена жилища"]
        assert [s["chunk_id"] for s in data["sources"]] == [h[1]["chunk_id"] for h in HITS] + ["card:building:x"]
        assert not data["cached"] and model.calls == 2 and agent.lock is api.gpu
        again = c.post("/ask", json={"question": "Сколько стоит жилище 7 уровня?"}).json()
        assert again["cached"] and model.calls == 2 and c.get("/config").json()["asks_left"] == 1
    asks = [json.loads(line) for line in (tmp_path / "journal" / "asks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert asks[0]["agent"] == {"route": "always", "searches": ["В источниках цена жилища"], "calls": 2}


def test_a_repeated_question_comes_from_the_cache_and_costs_no_daily_answer(make_client, tmp_path):
    model = FakeClient()
    client, _ = make_client(real_assistant(tmp_path / "answers", model), H3RAG_DAILY_ASKS="2")
    with client as c:
        first = c.post("/ask", json={"question": "Сколько здоровья у Архангела?"}).json()
        again = c.post("/ask", json={"question": "Сколько здоровья у Архангела?"}).json()
        assert model.calls == 1 and not first["cached"] and again["cached"] and again["answer"] == first["answer"]
        assert c.get("/config").json()["asks_left"] == 1  # the cached answer gave its count back
    asks = [json.loads(line) for line in (tmp_path / "journal" / "asks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [a["cached"] for a in asks] == [False, True] and all("answer_ms" in a for a in asks)


def test_the_examples_are_answered_in_advance(make_client, tmp_path):
    model = FakeClient()
    client, _ = make_client(real_assistant(tmp_path / "answers", model), H3RAG_PREWARM="1",
                            ANTHROPIC_API_KEY="test")
    with client as c:
        deadline = time.time() + 10
        while c.get("/health").json()["prewarm"]["state"] == "running" and time.time() < deadline:
            time.sleep(0.05)
        assert c.get("/health").json()["prewarm"] == {"state": "done", "done": len(EXAMPLES), "failed": 0,
                                                      "total": len(EXAMPLES)}
        assert model.calls == len(EXAMPLES)
        clicked = c.post("/ask", json={"question": EXAMPLES[0], "version": None}).json()
        assert clicked["cached"] and model.calls == len(EXAMPLES)  # a click on an example asks no model


@pytest.fixture
def silent_server():
    """A model address that takes the connection and never answers: a hung proxy."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    held, stop = [], threading.Event()

    def accept():
        server.settimeout(0.2)
        while not stop.is_set():
            try:
                held.append(server.accept()[0])
            except OSError:
                pass

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.getsockname()[1]}"
    stop.set()
    thread.join()
    for conn in held:
        conn.close()
    server.close()


def test_a_hung_model_ends_in_a_clear_503(make_client, tmp_path, monkeypatch, silent_server):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", silent_server)
    assistant = real_assistant(tmp_path / "answers", timeout=0.5, max_retries=1)  # the SDK client itself
    client, _ = make_client(assistant)
    with client as c:
        started = time.perf_counter()
        resp = c.post("/ask", json={"question": "Сколько здоровья у Архангела?"})
        assert resp.status_code == 503 and "не ответила" in resp.json()["detail"]
        assert time.perf_counter() - started < 30  # two tries of 0.5 s and a pause: ~3 s, more on a loaded machine


def test_the_access_code_guards_everything_but_the_page(make_client):
    client, _ = make_client(H3RAG_ACCESS_CODE="грифон")
    with client as c:
        assert c.get("/config").json()["access_required"] is True
        assert c.post("/ask", json={"question": "q"}).status_code == 401
        assert c.post("/search", json={"question": "q"}, headers={"X-Access-Code": quote("нет")}).status_code == 401
        ok = c.post("/search", json={"question": "q"}, headers={"X-Access-Code": quote("грифон")})  # as the page sends it
        assert ok.status_code == 200 and c.get("/").status_code == 200


def test_limits_stop_a_burst_and_the_day(make_client):
    client, _ = make_client(H3RAG_ASKS_PER_MIN="2", H3RAG_DAILY_ASKS="3")
    with client as c:
        codes = [c.post("/ask", json={"question": "q"}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]  # two a minute
        assert "минуту" in c.post("/ask", json={"question": "q"}).json()["detail"]
        assert c.get("/config").json()["asks_left"] == 1


def test_the_day_limit_holds_for_everyone_and_resets_tomorrow():
    days = iter(["d1", "d1", "d1", "d1", "d2", "d2"])
    guard = Guard(asks_per_minute=0, asks_per_day=2, today=lambda: next(days))
    assert [guard.take("ask", "a"), guard.take("ask", "b"), guard.take("ask", "c")] == [None, None, "day"]
    assert guard.take("ask", "a") is None  # a new day


def test_asks_and_ratings_go_to_the_journal_and_long_sources_are_clipped(make_client, tmp_path):
    client, _ = make_client(H3RAG_SOURCE_CHARS="40")
    with client as c:
        data = c.post("/ask", json={"question": "Сколько здоровья у Архангела?"}).json()
        assert data["sources"][0]["text"].endswith("…") and len(data["sources"][0]["text"]) <= 41
        assert c.post("/feedback", json={"ask_id": data["ask_id"], "rating": "up"}).json() == {"status": "ok"}
        assert c.post("/feedback", json={"ask_id": "x", "rating": "maybe"}).status_code == 422
    asks = [json.loads(line) for line in (tmp_path / "journal" / "asks.jsonl").read_text(encoding="utf-8").splitlines()]
    rated = json.loads((tmp_path / "journal" / "feedback.jsonl").read_text(encoding="utf-8"))
    assert asks[0]["question"] == "Сколько здоровья у Архангела?" and asks[0]["sources"][0] == "card:creature:archangel"
    assert rated["ask_id"] == data["ask_id"] and rated["rating"] == "up" and "at" in rated


def test_the_journal_summary_counts_asks_waits_and_ratings(tmp_path):
    rows = [{"at": "2026-10-21T10:00:00+00:00", "question": "Q1", "refusal": False, "cached": False,
             "retrieve_ms": 500, "answer_ms": 4000},
            {"at": "2026-10-21T10:01:00+00:00", "question": "q1 ", "refusal": False, "cached": True,
             "retrieve_ms": 450, "answer_ms": 3},
            {"at": "2026-10-19T10:00:00+00:00", "question": "Q2", "refusal": True, "retrieve_ms": 600,
             "generate_ms": 6000},  # an old record: no cached, no answer_ms
            {"at": "2026-10-21T11:00:00+00:00", "question": "сколько хп у чарика", "refusal": False, "cached": False,
             "retrieve_ms": 500, "answer_ms": 5000, "understood": {"entities": [], "added": []}}]
    (tmp_path / "asks.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (tmp_path / "feedback.jsonl").write_text(json.dumps({"at": "x", "ask_id": "a", "rating": "down",
                                                         "comment": "не та версия"}), encoding="utf-8")
    from datetime import datetime, timezone
    s = summary(tmp_path, now=datetime(2026, 10, 21, 12, tzinfo=timezone.utc))
    assert (s["asks"], s["last_day"], s["questions"], s["refusals"], s["cached"]) == (4, 3, 3, 1, 1)
    assert s["answer_ms"] == {"p50": 5000, "p95": 6000}  # new answers only
    assert s["no_entity"] == ["сколько хп у чарика"]  # what the slang list may lack
    assert s["ratings"] == {"up": 0, "down": 1} and s["comments"][0]["comment"] == "не та версия"


def test_the_journal_takes_percentiles_as_the_evaluation_does(tmp_path):
    from h3rag.evaluation.metrics import percentile
    waits = [1000, 2000, 3000, 4000]
    rows = [{"at": "2026-10-21T10:00:00+00:00", "question": f"Q{i}", "cached": False, "retrieve_ms": w,
             "answer_ms": w} for i, w in enumerate(waits)]
    (tmp_path / "asks.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    s = summary(tmp_path)
    assert s["answer_ms"] == {"p50": percentile(waits, 50), "p95": percentile(waits, 95)} == {"p50": 2000, "p95": 4000}


def test_the_h3rag_command_is_make_ask():
    import importlib
    import tomllib
    with open("pyproject.toml", "rb") as f:
        target = tomllib.load(f)["project"]["scripts"]["h3rag"]
    module, name = target.split(":")
    assert target == "h3rag.ask:main" and callable(getattr(importlib.import_module(module), name))


def test_compose_publishes_ports_on_this_machine_only():
    services = yaml.safe_load(open("docker-compose.yml", encoding="utf-8"))["services"]
    ports = [p for s in services.values() for p in s.get("ports") or []]
    assert ports and all(p.startswith("127.0.0.1:") for p in ports)
    images = [s["image"] for s in services.values() if "image" in s]
    assert images and all(":" in i and not i.endswith(":latest") for i in images)


def test_a_failing_model_is_a_503_and_search_still_works(make_client):
    client, _ = make_client(FakeAssistant(fail=True))
    with client as c:
        resp = c.post("/ask", json={"question": "q"})
        assert resp.status_code == 503 and resp.json()["detail"] == "Модель недоступна: RuntimeError."
        assert c.post("/search", json={"question": "q"}).status_code == 200
        assert c.get("/health").json()["generator"] == "claude-sonnet-5"


def test_a_client_is_the_address_the_nearest_proxy_reports():
    def request(**headers):
        return SimpleNamespace(headers=headers, client=SimpleNamespace(host="10.0.0.1"))
    assert client_of(request()) == "10.0.0.1"
    assert client_of(request(**{"cf-connecting-ip": "1.1.1.1", "x-forwarded-for": "9.9.9.9"})) == "1.1.1.1"
    # the first addresses of X-Forwarded-For are what the visitor sent: a new one per request is not a new client
    assert client_of(request(**{"x-forwarded-for": "made-up, 2.2.2.2"})) == "2.2.2.2"
    guard = Guard(asks_per_minute=1, asks_per_day=0)
    taken = [guard.take("ask", client_of(request(**{"x-forwarded-for": f"fake{i}, 2.2.2.2"}))) for i in range(2)]
    assert taken == [None, "minute"]


def test_counters_of_clients_gone_quiet_are_dropped(monkeypatch):
    monkeypatch.setattr(guard_module, "MAX_CLIENTS", 3)
    now = [0.0]
    guard = Guard(asks_per_day=0, clock=lambda: now[0])
    for client in "abc":
        guard.take("search", client)
    now[0] = 30.0
    guard.take("search", "d")  # the three are still within their minute: kept
    assert len(guard.recent) == 4
    now[0] = 70.0
    guard.take("search", "e")
    assert set(guard.recent) == {("search", "d"), ("search", "e")}


def test_a_failed_answer_is_logged_and_not_counted_in_the_day(make_client, caplog):
    client, _ = make_client(FakeAssistant(fail=True), H3RAG_DAILY_ASKS="5")
    with client as c, caplog.at_level("ERROR", logger="uvicorn.error"):
        assert c.post("/ask", json={"question": "q"}).status_code == 503
        assert c.get("/config").json()["asks_left"] == 5
    assert "RuntimeError" in caplog.text and "no key" in caplog.text  # the trace: whose trouble it was
