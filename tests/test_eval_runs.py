import json

import pytest

from h3rag.evaluation.compare import compare, comparable
from h3rag.evaluation.labels import label_questions
from h3rag.evaluation.report import category_table, misses, runs_table
from h3rag.evaluation.runs import assign_splits, evaluate, load_run, named_path, resolve, save_run
from h3rag.evaluation.stats import paired_bootstrap

TEXTS = {
    "d:1": "| Существо | Здоровье |\n|---|---|\n| Архангел | 250 |\n| Ангел | 200 |",
    "d:2": "[SoD] Правило старое.\n\n[HotA] Правило новое.",
}
QUESTIONS = [
    {"id": "q001", "category": "comparison", "question": "Кто крепче?", "question_en": "Who is tougher?",
     "version": None, "evidence": [{"doc_id": "d:1", "quote": "Архангел | 250", "fact": "Архангел"},
                                   {"doc_id": "d:1", "quote": "Ангел | 200", "fact": "Ангел"}]},
    {"id": "q002", "category": "version", "question": "Какое правило в SoD?", "question_en": "SoD rule?",
     "version": "SoD", "evidence": [{"doc_id": "d:2", "quote": "Правило старое."}],
     "other_version_evidence": [{"doc_id": "d:2", "quote": "Правило новое."}]},
    {"id": "q003", "category": "no_answer", "question": "Сколько стоит игра?", "question_en": "Price?",
     "version": None, "evidence": []},
]
QUERIES = {"ru": "question", "en": "question_en"}


def span(doc_id, needle):
    start = TEXTS[doc_id].index(needle)
    return {"doc_id": doc_id, "start": start, "end": start + len(needle)}


CHUNKS = [
    {"chunk_id": "d:1#r0", "sources": [span("d:1", "| Архангел | 250 |")]},
    {"chunk_id": "d:1#r1", "sources": [span("d:1", "| Ангел | 200 |")]},
    {"chunk_id": "d:1#t", "sources": [{"doc_id": "d:1", "start": 0, "end": len(TEXTS["d:1"])}]},
    {"chunk_id": "d:2#p0", "sources": [span("d:2", "[SoD] Правило старое.")]},
    {"chunk_id": "d:2#p1", "sources": [span("d:2", "[HotA] Правило новое.")]},
]
RANKINGS = {
    "Кто крепче?": ["d:1#r1", "d:2#p0", "d:1#r0"],
    "Who is tougher?": ["d:1#t"],
    "Какое правило в SoD?": ["d:2#p1", "d:2#p0"],
}


def search(query):
    return [(chunk_id, 1 - i / 10) for i, chunk_id in enumerate(RANKINGS.get(query, []))]


def run_of(results, variant="v"):
    return {"format": 1, "name": None, "setup": {"chunking": {"variant": variant}, "retriever": {"kind": "dense"},
                                                 "golden": {"sha256": "g"}, "corpus": {"c": "h"}},
            "eval": {"k": [1, 3, 5, 10], "mrr_k": 10}, "summary": {}, "results": results}


@pytest.fixture
def results():
    labels = label_questions(QUESTIONS, TEXTS, CHUNKS)
    return evaluate(QUESTIONS, labels, search, QUERIES, depth=10, keep=2, splits=assign_splits(QUESTIONS, 0.3))


def test_labels_map_quotes_to_chunks_by_position():
    labels = label_questions(QUESTIONS, TEXTS, CHUNKS)
    assert labels["q001"]["facts"] == {"Архангел": {"d:1#r0", "d:1#t"}, "Ангел": {"d:1#r1", "d:1#t"}}
    assert labels["q001"]["other_version"] is None
    assert labels["q002"]["facts"] == {"-": {"d:2#p0"}} and labels["q002"]["other_version"] == {"d:2#p1"}
    assert labels["q003"]["facts"] == {}


def test_labels_refuse_a_missing_quote_or_an_uncovered_fact():
    broken = [{**QUESTIONS[1], "evidence": [{"doc_id": "d:2", "quote": "Правило другое."}]}]
    with pytest.raises(ValueError, match="quote not found"):
        label_questions(broken, TEXTS, CHUNKS)
    with pytest.raises(ValueError, match="no chunk holds fact"):
        label_questions(QUESTIONS[:1], TEXTS, [c for c in CHUNKS if c["chunk_id"].startswith("d:2")])


def test_evaluate_records_fact_ranks_per_language(results):
    by_key = {(r["qid"], r["lang"]): r for r in results}
    assert len(results) == 6
    assert by_key[("q001", "ru")]["fact_ranks"] == {"Архангел": 3, "Ангел": 1}
    assert by_key[("q001", "en")]["fact_ranks"] == {"Архангел": 1, "Ангел": 1}  # the whole table holds both
    assert by_key[("q001", "ru")]["top"] == [["d:1#r1", 1.0], ["d:2#p0", 0.9]]  # keep=2
    assert by_key[("q002", "ru")]["fact_ranks"] == {"-": 2} and by_key[("q002", "ru")]["other_version_rank"] == 1
    assert by_key[("q003", "ru")]["fact_ranks"] == {} and "other_version_rank" not in by_key[("q003", "ru")]


def test_the_first_search_is_a_warm_up():
    calls = []
    labels = label_questions(QUESTIONS, TEXTS, CHUNKS)
    evaluate(QUESTIONS, labels, lambda q: calls.append(q) or [], QUERIES, 10, 2, assign_splits(QUESTIONS, 0.3))
    assert len(calls) == 1 + len(QUESTIONS) * len(QUERIES)


def test_variants_are_asked_only_for_the_questions_that_have_them(tmp_path):
    from h3rag.evaluation.golden import load_questions
    golden, variants = tmp_path / "golden.yaml", tmp_path / "player.yaml"
    golden.write_text(json.dumps({"questions": QUESTIONS}, ensure_ascii=False), encoding="utf-8")
    variants.write_text(json.dumps({"questions": [{"id": "q001", "player": "кто крепче арх или ангел",
                                                   "typo": "Кто крпече?"}]}, ensure_ascii=False), encoding="utf-8")
    questions = load_questions({"golden": str(golden), "variants": str(variants)})
    assert questions[0]["question_player"] == "кто крепче арх или ангел" and "question_player" not in questions[1]
    labels = label_questions(questions, TEXTS, CHUNKS)
    queries = {**QUERIES, "player": "question_player", "typo": "question_typo"}
    got = evaluate(questions, labels, search, queries, 10, 2, assign_splits(questions, 0.3))
    assert [r["qid"] for r in got if r["lang"] in ("player", "typo")] == ["q001", "q001"]
    assert load_questions({"golden": str(golden), "variants": str(tmp_path / "none.yaml")})[0].get("question_typo") is None
    variants.write_text(json.dumps({"questions": [{"id": "q001", "player": ["кто крепче арх или ангел",
                                                                         "арх или ангел хп"]}]}, ensure_ascii=False),
                        encoding="utf-8")
    questions = load_questions({"golden": str(golden), "variants": str(variants)})
    got = evaluate(questions, label_questions(questions, TEXTS, CHUNKS), search, queries, 10, 2,
                   assign_splits(questions, 0.3))
    player = [r for r in got if r["lang"] == "player"]
    assert [(r["qid"], r["query"]) for r in player] == [("q001", "кто крепче арх или ангел"), ("q001~2", "арх или ангел хп")]
    assert player[0]["split"] == player[1]["split"]  # a formulation keeps its question's split and labels
    variants.write_text(json.dumps({"questions": [{"id": "q999", "player": "x"}]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        load_questions({"golden": str(golden), "variants": str(variants)})


def test_a_question_set_replaces_the_golden_file_without_variants():
    from h3rag.evaluation.golden import question_set
    cfg = {"golden": "questions.yaml", "variants": "player.yaml", "synthetic": "synthetic.yaml", "k": [5]}
    assert question_set(cfg, "golden") is cfg
    assert question_set(cfg, "synthetic") == {**cfg, "golden": "synthetic.yaml", "variants": None}


def test_evaluate_keeps_the_time_of_each_step():
    labels = label_questions(QUESTIONS, TEXTS, CHUNKS)
    timed = evaluate(QUESTIONS, labels, search, QUERIES, 10, 2, assign_splits(QUESTIONS, 0.3),
                     steps=lambda: {"retrieve": 1.04, "rerank": 2.0})
    assert all(r["stages_ms"] == {"retrieve": 1.0, "rerank": 2.0} for r in timed)
    untimed = evaluate(QUESTIONS, labels, search, QUERIES, 10, 2, assign_splits(QUESTIONS, 0.3), steps=lambda: None)
    assert not any("stages_ms" in r for r in untimed)


def test_splits_take_a_share_of_every_category_and_keep_version_pairs_together():
    questions = [{"id": f"q{i:03d}", "category": "numeric"} for i in range(20)]
    for i, entity in enumerate(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"]):
        questions.append({"id": f"v{i:02d}", "category": "version", "entities": [entity]})
    splits = assign_splits(questions, 0.3)
    assert sum(splits[q["id"]] == "dev" for q in questions if q["category"] == "numeric") == 6
    assert sum(splits[q["id"]] == "dev" for q in questions if q["category"] == "version") == 2  # target 3: one pair fits
    for pair in range(0, 10, 2):
        assert splits[f"v{pair:02d}"] == splits[f"v{pair + 1:02d}"]
    assert assign_splits(list(reversed(questions)), 0.3) == splits  # the file order does not matter


def test_run_file_round_trip_with_a_line_per_result(tmp_path, results):
    path = tmp_path / "runs" / "000_x.json"
    save_run(run_of(results), path)
    assert load_run(path) == json.loads(json.dumps(run_of(results)))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert sum('"qid"' in line for line in lines) == len(results)


def test_named_runs_are_numbered_and_resolved(tmp_path):
    first = named_path(tmp_path, "baseline")
    assert first.name == "000_baseline.json"
    first.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        named_path(tmp_path, "baseline")
    assert named_path(tmp_path, "baseline", force=True) == first
    assert named_path(tmp_path, "rows").name == "001_rows.json"
    with pytest.raises(SystemExit):
        named_path(tmp_path, "a b")
    last = tmp_path / "last.json"
    last.write_text("{}", encoding="utf-8")
    assert resolve("0", tmp_path, last) == first == resolve("baseline", tmp_path, last)
    assert resolve("last", tmp_path, last) == last
    with pytest.raises(SystemExit):
        resolve("nothing", tmp_path, last)


def row_cells(table, first):
    row = next(line for line in table.splitlines() if line.startswith(f"| {first} "))
    return [cell.strip() for cell in row.strip("|").split("|")]


def test_report_tables_and_misses(results):
    run = run_of(results)
    table = category_table(run, ["recall@1", "complete@3"], lang="ru")
    assert "no_answer" not in table  # nothing to score
    assert row_cells(table, "all") == ["all", "2", "0.250", "1.000"]
    assert row_cells(table, "comparison") == ["comparison", "1", "0.500", "1.000"]
    assert row_cells(runs_table([("x", run)], ["recall@1"], lang="ru"), "x")[:5] == ["x", "v", "dense", "2", "0.250"]
    text = misses(run, 1, lang="ru")
    assert "found at: Архангел 3, Ангел 1" in text and "q002" in text and "rank 2" in text
    assert "q003" not in text  # no_answer has nothing to miss


def test_compare_pairs_queries_and_counts_wins(results):
    better = json.loads(json.dumps(results))
    for r in better:
        r["fact_ranks"] = {fact: 1 for fact in r["fact_ranks"]}
    rows = compare(run_of(results), run_of(better), ["recall@1"], lang="ru", samples=200)
    overall = rows[0]
    assert overall[:5] == ["recall@1", "all", 2, "0.250", "1.000"]
    assert overall[5] == "+0.750" and overall[7] == "2 / 0"
    assert comparable(run_of(results), run_of(better)) == []
    other = run_of(better)
    other["setup"]["golden"] = {"sha256": "changed"}
    assert comparable(run_of(results), other)
    same_texts = [run_of(results), run_of(better)]
    for run, files in zip(same_texts, ("h1", "h2")):  # metadata changed, texts did not
        run["setup"]["corpus"], run["setup"]["texts_sha256"] = {"c": files}, "t"
    assert comparable(*same_texts) == []


def test_paired_bootstrap():
    assert paired_bootstrap([], []) is None
    same = paired_bootstrap([1, 0, 1], [1, 0, 1])
    assert same["delta"] == 0 and same["low"] == same["high"] == 0
    up = paired_bootstrap([0, 0, 0, 0], [1, 1, 1, 1])
    assert up["low"] == up["high"] == 1 and up["better"] == 4 and up["worse"] == 0
    noisy = ([0, 1, 0, 1, 1], [1, 1, 0, 0, 1])
    assert paired_bootstrap(*noisy, seed=1) == paired_bootstrap(*noisy, seed=1)


def test_a_text_file_hashes_the_same_with_either_line_ends(tmp_path):
    from h3rag.hashing import file_sha256, text_sha256
    lf, crlf = tmp_path / "lf.yaml", tmp_path / "crlf.yaml"
    lf.write_bytes(b"a: 1\nb: 2\n")
    crlf.write_bytes(b"a: 1\r\nb: 2\r\n")
    assert text_sha256(lf) == text_sha256(crlf) == file_sha256(lf)  # an LF file keeps its old hash
