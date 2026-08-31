from types import SimpleNamespace

from fakes import message, sdk_messages
from h3rag.evaluation.answer_report import compare
from h3rag.evaluation.answers import expect_found, expected, summarize_answers
from h3rag.evaluation.judge import Judge, parse_verdict
from h3rag.generate.answer import Generator, missing, parse_answer, user_message
from h3rag.generate.assistant import Assistant, widen
from h3rag.generate.llm import LLM
from h3rag.pipeline import second_chance_settings

HITS = [(0.9, {"chunk_id": "a", "text": "Архангел: здоровье 250", "page": 169, "versions": ["SoD", "HotA"]}),
        (0.8, {"chunk_id": "b", "text": "[HotA] Некромантия: 5/10/15%", "doc_id": "hota_doc:ru:x", "title": "Навыки",
               "url": "https://h3hota.com/ru/documentation#x", "versions": ["HotA"]}),
        (0.7, {"chunk_id": "c", "text": "без страницы", "doc_id": "card:x", "title": "X", "versions": ["SoD"]})]


def test_citations_and_the_refusal_marker_are_read_by_code():
    assert parse_answer("Здоровье 250 [1]. Это видно и в [1, 3].", 3) == \
        {"answer": "Здоровье 250 [1]. Это видно и в [1, 3].", "refusal": False, "citations": [1, 3],
         "invalid_citations": [], "quotes": []}  # a reply without tags: an older prompt
    assert parse_answer("См. [2-3] и [7].", 3)["citations"] == [2, 3]
    assert parse_answer("См. [2-3] и [7].", 3)["invalid_citations"] == [7]
    assert parse_answer("NO_ANSWER\nВ источниках нет цен.", 3)["refusal"]
    assert parse_answer("**NO ANSWER**: nothing", 3)["refusal"]
    assert not parse_answer("Ответ: NO_ANSWER не нужен [1]", 3)["refusal"]  # only on the first line


SOURCES = ["Охотник за головами: упреждающий выстрел срабатывает на каждый выстрел противника по отряду.",
           "Мат = √(((Nнач + 1) × Зд.) / (ΣЗд. + Зд.) − 1) × 100%",
           "| Цена | 1000 |"]


def test_quotes_come_first_and_code_looks_each_up_in_its_source():
    reply = ("<quotes>\n[1] «упреждающий выстрел срабатывает на каждый выстрел противника»\n"
             "[2] «Мат = √(((Nнач + 1) × Зд.) / (ΣЗд. + Зд.) − 1)»\n"
             "- [1] «Охотник за головами» … «по отряду»\n"
             "[3] «Цена: 1000»\n[2] «на каждую атаку»\n[9] «нет такого источника»\n</quotes>\n"
             "<answer>\nОн стреляет на каждый выстрел по нему [1]; формула в [2].\n</answer>")
    parsed = parse_answer(reply, 3, SOURCES)
    assert parsed["answer"] == "Он стреляет на каждый выстрел по нему [1]; формула в [2]."
    assert parsed["citations"] == [1, 2] and not parsed["refusal"]  # the quotes' numbers are not citations
    assert [(q["n"], q["found"]) for q in parsed["quotes"]] == \
        [(1, True), (2, True), (1, True), (1, True), (3, True), (2, False), (9, False)]
    # case, punctuation and table markup aside; a paraphrase is not found; "…" skips words in between
    assert parse_answer("<quotes>\n[1] «Охотник … по отряду»\n</quotes>\n<answer>Да [1]</answer>", 3,
                        SOURCES)["quotes"][0]["found"]
    assert not parse_answer("<quotes>\n[1] «по отряду … Охотник»\n</quotes>\n<answer>Да [1]</answer>", 3,
                            SOURCES)["quotes"][0]["found"]  # the parts in the source's order


def test_a_refusal_after_empty_quotes_and_its_sentence_on_what_is_missing():
    reply = "<quotes>\n</quotes>\n<answer>\nNO_ANSWER\nВ источниках нет стоимости жилища 7 уровня Башни.\n</answer>"
    parsed = parse_answer(reply, 3, SOURCES)
    assert parsed["refusal"] and parsed["quotes"] == []
    assert missing(parsed["answer"]) == "В источниках нет стоимости жилища 7 уровня Башни."
    assert missing("**NO_ANSWER**\n\nThe sources lack the price.") == "The sources lack the price."
    assert missing("NO_ANSWER;\n— В источниках нет цены.") == "В источниках нет цены."  # not ";": run 021
    assert missing("NO_ANSWER") is None
    # a reply cut off before <answer>: what follows the quotes is the answer
    assert parse_answer("<quotes>\n[3] «Цена | 1000»\n</quotes>\nЦена 1000 [3].", 3, SOURCES)["answer"] == \
        "Цена 1000 [3]."


def test_the_prompt_numbers_the_sources_and_names_the_version():
    text = user_message("Сколько здоровья у Архангела?", HITS, version="SoD")
    assert "[1] стр. 169 · версии: SoD, HotA\nАрхангел: здоровье 250" in text
    assert "[2] HotA: Навыки · версии: HotA" in text
    assert "Версия игры, о которой спрашивают: SoD" in text and text.endswith("Вопрос: Сколько здоровья у Архангела?")
    assert "Язык ответа" not in text  # a question in the corpus language: the prompt as measured in run 001
    assert "Язык ответа: английский" in user_message("How much health does an Archangel have?", HITS)


class FakeClient:
    def __init__(self, texts):
        self.texts, self.calls = list(texts), 0
        self.messages = sdk_messages(self.create)

    def create(self, **request):
        self.calls += 1
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return message(text, request["model"])


def test_the_llm_cache_pays_for_a_request_once(tmp_path):
    client = FakeClient(["ответ [1]"])
    llm = LLM("m", 100, "low", cache_dir=tmp_path, client=client)
    first, second = llm.complete("s", "u"), llm.complete("s", "u")
    assert not first["cached"] and second["cached"] and second["text"] == "ответ [1]" and client.calls == 1
    llm.complete("s", "u", attempt=1)  # asking again goes past the cache
    assert client.calls == 2


def test_the_service_bounds_the_sdk_call_and_evaluation_keeps_its_defaults(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    bounded = LLM("m", 100, timeout=30, max_retries=1)
    assert bounded.client.timeout == 30 and bounded.client.max_retries == 1
    assert bounded.chat_model._client is bounded.client  # ChatAnthropic sends through it
    default = LLM("m", 100).client
    assert default.timeout != 30 and default.max_retries == 2  # the SDK's own


def test_no_more_calls_than_the_slots_go_out_at_once(tmp_path):
    import threading
    import time

    out, most, lock = [0], [0], threading.Lock()

    class SlowClient(FakeClient):
        def create(self, **request):
            with lock:
                out[0] += 1
                most[0] = max(most[0], out[0])
            time.sleep(0.05)
            with lock:
                out[0] -= 1
            return super().create(**request)

    llm = LLM("m", 100, cache_dir=tmp_path, client=SlowClient(["ответ"]), concurrency=2)
    threads = [threading.Thread(target=llm.complete, args=("s", f"u{i}")) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert most[0] == 2 and len(list(tmp_path.glob("*.json"))) == 6
    assert not list(tmp_path.glob("*.tmp"))  # every answer landed under its own key


def test_a_citation_is_checkable_when_its_source_has_a_page_or_a_url():
    gen = Generator(LLM("m", 100, client=FakeClient(["Только карточка [3]."])), "system")
    assert not gen.answer("q", HITS)["checkable"]
    gen = Generator(LLM("m", 100, client=FakeClient(["Документация [2]."])), "system")
    assert gen.answer("q", HITS)["checkable"]


class FakeRetriever:
    kind, collections, last_version = "x", [], None

    def __init__(self, scores):
        self.scores = scores

    def retrieve(self, query, version=None):
        return [(1.0, {**p, "rerank_score": s}) for (_, p), s in zip(HITS, self.scores)]


def test_the_gate_refuses_without_asking_the_model_when_no_source_is_close():
    client = FakeClient(["ответ [1]"])
    gen = Generator(LLM("m", 100, client=client), "system")
    weak = Assistant(FakeRetriever([0.01, 0.02, 0.0]), gen, refuse_below=0.05).ask("Кто такой Самурай?")
    assert weak["refusal"] and weak["gated"] and client.calls == 0 and weak["best_rerank"] == 0.02
    strong = Assistant(FakeRetriever([0.9, 0.1, 0.0]), gen, refuse_below=0.05).ask("Сколько здоровья у Архангела?")
    assert not strong["refusal"] and not strong["gated"] and strong["citations"] == [1] and client.calls == 1
    per_language = Assistant(FakeRetriever([0.03, 0.0, 0.0]), gen, refuse_below={"ru": 0.1, "en": 0.02})
    assert per_language.ask("Кто такой Самурай?")["gated"]  # 0.03 < 0.1
    assert not per_language.ask("Who is the Samurai?")["gated"]  # 0.03 >= 0.02: an English query scores lower


def test_the_judge_reply_is_validated_and_asked_again_once():
    good = '```json\n{"unsupported": [], "faithful": true, "correct": "partial", "mixes_versions": null, ' \
           '"declines": false, "comment": "ok"}\n```'
    assert parse_verdict(good)["correct"] == "partial"
    judge = Judge(LLM("m", 100, client=FakeClient(["не JSON", good])), "system")
    verdict = judge.grade("q", "ctx", "ответ", "эталон")
    assert verdict["faithful"] and len(verdict["calls"]) == 2
    broken = Judge(LLM("m", 100, client=FakeClient(['{"faithful": "yes"}'])), "system").grade("q", "c", "a", "r")
    assert "error" in broken


def record(category, refusal=False, correct=None, faithful=True, checkable=True, mixes=None, asked=None):
    judge = None if refusal else {"faithful": faithful, "correct": correct or "correct", "mixes_versions": mixes,
                                  "declines": False, "unsupported": [], "calls": []}
    return {"category": category, "refusal": refusal, "gated": False, "checkable": checkable and not refusal,
            "invalid_citations": [], "cited_relevant": True, "context_relevant": True, "asked_version": asked,
            "retrieve_ms": 400, "judge": judge,
            "gen": {"usage": {"input_tokens": 1000, "output_tokens": 100}, "ms": 900, "cached": False}}


def test_answer_scores_keep_answerable_and_no_answer_questions_apart():
    records = [record("numeric"), record("numeric", correct="incorrect", faithful=False),
               record("version", mixes=True, asked="SoD"), record("entity", refusal=True),
               record("no_answer", refusal=True), record("no_answer")]
    s = summarize_answers(records, {"input": 2.0, "output": 10.0})
    a = s["answerable"]
    assert a["n"] == 4 and a["false_refusal"] == 0.25 and a["correct"] == 0.5  # the refusal counts as not correct
    assert a["faithful"] == 0.667 and a["mixes_versions"] == 1.0 and a["n_versioned"] == 1
    assert s["no_answer"]["refused"] == 0.5
    assert s["generator"]["calls"] == 6 and s["generator"]["cost_usd"] == round((6000 * 2 + 600 * 10) / 1e6, 4)
    records[0]["gen"]["cached"] = True  # a cached call still counts in the cost of the run, not in the calls made
    s = summarize_answers(records, {"input": 2.0, "output": 10.0})
    assert s["generator"]["calls"] == 5 and s["generator"]["cached"] == 1 and s["generator"]["p50_ms"] == 900


def test_an_expected_number_is_found_only_as_a_number_of_its_own():
    assert expect_found("Пегас: 8 + 1 = 9; Серебряный пегас: 12 + 1 = 13 [1][3].", [9, 13])
    assert not expect_found("Пегас: 8, Серебряный пегас: 12; цена 1300 золота [9][13].", [9, 13])
    records = [record("spec_creature"), record("spec_creature"), record("spec_creature", refusal=True)]
    for r, found in zip(records, (True, False, False)):  # a refusal finds nothing
        r["expect_found"] = found
    assert summarize_answers(records)["answerable"]["expect_found"] == 0.333
    assert summarize_answers([record("numeric")])["answerable"]["expect_found"] is None


def test_an_expected_name_is_found_in_any_case_form_and_only_in_a_russian_answer():
    grail = [["Огненное божество", "Бог огня"]]
    assert expect_found("Строение Грааля Инферно — Бог огня [2].", names=grail)
    assert expect_found("Он даёт Духов Праотцев: +20 к защите [1].", names=[["Духи Праотцев"]])
    assert expect_found("Становится Костяным драконом: скорость 9 [3].", [9], [["Костяной дракон"]])
    assert not expect_found("Становится Скелетом: скорость 4 [3].", [4], [["Костяной дракон"]])
    assert not expect_found("Вампиры, магическая гильдия [1].", names=[["Вампир-маг"]])  # a list, not the name
    q = {"expect_names": grail}
    ans = {"refusal": False, "answer": "Every week becomes the Week of the Imp [2]."}
    assert expected(q, "en", ans) is None and expected(q, "ru", ans) is False  # the names are Russian
    defense = {"refusal": False, "answer": "+20 to the hero's defense when defending [1]."}
    assert expected({**q, "expect": [20]}, "en", defense) and expected({}, "ru", defense) is None


def hit(chunk_id, text=None):
    return (1.0, {"chunk_id": chunk_id, "text": text or f"текст {chunk_id} " + " ".join(chunk_id * 6), "page": 1,
                  "versions": ["SoD", "HotA"], "rerank_score": 0.5})


class TwoQueries:
    """A retriever with one ranking for the question and another for any other query (the model's sentence)."""
    kind, collections, last_version = "x", [], None

    def __init__(self, ranking, other):
        self.ranking, self.other, self.queries = ranking, other, []

    def retrieve(self, query, version=None):
        self.queries.append((query, version))
        return self.ranking if len(self.queries) == 1 else self.other


REFUSED = "<quotes>\n</quotes>\n<answer>\nNO_ANSWER\nВ источниках нет цены жилища.\n</answer>"


def test_a_refusal_gets_a_second_chance_over_more_sources():
    ranking = [hit(f"r{i}") for i in range(1, 11)]
    found = [hit("r2"), hit("p1"), hit("p2")]  # the model's sentence finds one source it has read and two new
    client = FakeClient([REFUSED, "<quotes>\n[6] «текст p1»\n</quotes>\n<answer>Цена в [6].</answer>"])
    assistant = Assistant(TwoQueries(ranking, found), Generator(LLM("m", 100, client=client), "system"), k=5,
                          second={"sources": 10, "search": True})
    res = assistant.ask("Сколько стоит жилище?")
    assert client.calls == 2 and not res["refusal"] and res["citations"] == [6] and res["quotes"][0]["found"]
    assert [p["chunk_id"] for _, p in res["hits"]] == ["r1", "r2", "r3", "r4", "r5", "p1", "p2", "r6", "r7", "r8"]
    assert assistant.retriever.queries[1] == ("В источниках нет цены жилища.", "any")  # no version: no filter
    second = res["second"]
    assert second["answered"] and second["added"] == ["p1", "p2", "r6", "r7", "r8"]
    assert second["first_answer"].startswith("NO_ANSWER") and second["gen"]["usage"]["output_tokens"] == 20


def test_an_honest_refusal_stays_one_and_nothing_new_asks_nothing():
    ranking = [hit(f"r{i}") for i in range(1, 6)]
    client = FakeClient([REFUSED])
    gen = Generator(LLM("m", 100, client=client), "system")
    wide = Assistant(TwoQueries(ranking, ranking), gen, k=5, second={"sources": 10, "search": False})
    assert wide.ask("Кто такой Самурай?")["second"] is None and client.calls == 1  # no hits past the first five
    again = Assistant(TwoQueries(ranking + [hit("r6")], [hit("p1")]), gen, k=5, second={"sources": 10, "search": True})
    res = again.ask("Кто такой Самурай?")
    assert res["refusal"] and res["second"] and not res["second"]["answered"] and client.calls == 3
    off = Assistant(TwoQueries(ranking, ranking), gen, k=5)
    assert off.ask("Кто такой Самурай?")["second"] is None and client.calls == 4


def test_the_second_chance_is_on_as_configured_unless_overridden():
    cfg = {"enabled": False, "sources": 10, "search": True}
    assert second_chance_settings(cfg) is None and second_chance_settings(None, True) is None
    assert second_chance_settings(cfg, True) == {"sources": 10, "search": True}
    assert second_chance_settings({"sources": 10, "search": True}) == {"sources": 10, "search": True}
    assert second_chance_settings({**cfg, "enabled": True}, False) is None


def test_a_new_source_that_repeats_one_taken_gives_its_place_to_the_next():
    long = "Архангел воскрешает союзников один раз за бой на здоровье двадцать пять единиц за каждого"
    hits = [hit("r1", long), hit("r2")]
    more = [hit("copy", long + " ещё"), hit("p1")]
    assert [p["chunk_id"] for _, p in widen(hits, more, 3, threshold=0.5)] == ["r1", "r2", "p1"]
    assert [p["chunk_id"] for _, p in widen(hits, more, 3)] == ["r1", "r2", "copy"]


def test_inexact_answers_quotes_and_the_second_chance_are_counted():
    records = [record("numeric"), record("numeric", correct="partial"), record("numeric", faithful=False),
               record("entity", refusal=True), record("no_answer", refusal=True)]
    records[0]["quotes"] = [{"n": 1, "text": "a", "found": True}, {"n": 2, "text": "b", "found": False}]
    records[1]["quotes"] = records[2]["quotes"] = []
    records[2]["second"] = {"query": "q", "added": ["x"], "retrieve_ms": 100, "answered": True, "first_answer": "",
                            "gen": {"usage": {"input_tokens": 2000, "output_tokens": 50}, "ms": 1100, "cached": False}}
    s = summarize_answers(records, {"input": 2.0, "output": 10.0})
    a = s["answerable"]
    assert a["inexact"] == 0.667 and a["quotes_found"] == 0.5 and a["quoted"] == 0.333
    assert a["second_ran"] == 1 and a["second_answered"] == 1 and s["no_answer"]["second_ran"] == 0
    t = s["timing"]
    assert t["second_ran"] == 1 and t["second_ms"] == 1200 and t["p95_ms"] == 900 + 1200
    assert t["second_cost_usd"] == round((2000 * 2 + 50 * 10) / 1e6, 4)
    assert s["generator"]["calls"] == 6  # five answers and one second chance


def test_two_runs_are_compared_query_by_query():
    base = [record("numeric"), record("numeric", correct="partial"), record("entity", refusal=True)]
    run = [record("numeric"), record("numeric"), record("entity")]
    for i, (a, b) in enumerate(zip(base, run)):
        a["qid"] = b["qid"] = f"q{i}"
        a["lang"] = b["lang"] = "ru"
    rows = {row[0]: row for row in compare(base, run, {"samples": 1000, "seed": 0})}
    assert rows["correct"][1:4] == [3, "0.333", "1.000"] and rows["correct"][5:] == [2, 0]
    assert rows["inexact"][1] == 2 and rows["inexact"][5:] == [0, 1]  # lower is better: the partial went away
