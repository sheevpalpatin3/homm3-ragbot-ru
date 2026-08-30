from math import log2

import pytest

from h3rag.evaluation.metrics import (complete, first_rank, latency, mrr, ndcg, percentile, question_scores,
                                      recall, summarize)


def test_first_rank():
    assert first_rank(["a", "b", "c"], {"c", "x"}) == 3
    assert first_rank(["a", "b"], {"x"}) is None


def test_one_fact():
    ranks = [3]
    assert recall(ranks, 1) == 0 and recall(ranks, 3) == 1
    assert mrr(ranks, 10) == pytest.approx(1 / 3)
    assert mrr([11], 10) == 0  # past the cutoff
    assert ndcg(ranks, 10) == pytest.approx(1 / log2(4))


def test_two_facts_need_both():
    ranks = [1, 4]
    assert recall(ranks, 3) == 0.5 and complete(ranks, 3) == 0 and complete(ranks, 5) == 1
    ideal = 1 + 1 / log2(3)
    assert ndcg(ranks, 3) == pytest.approx(1 / ideal)
    assert ndcg(ranks, 10) == pytest.approx((1 + 1 / log2(5)) / ideal)
    assert recall([None, 2], 10) == 0.5 and mrr([None, 2], 10) == 0.5


def test_ndcg_with_one_chunk_holding_two_facts_is_capped():
    assert ndcg([1, 1], 10) == 1.0  # one whole-table chunk at the top holds both rows
    assert ndcg([2, 2], 10) == pytest.approx(2 / log2(3) / (1 + 1 / log2(3)))
    assert ndcg([None], 10) == 0


def test_question_scores_and_other_version():
    assert question_scores({"fact_ranks": {}}, [5], 10) == {}  # no_answer
    scores = question_scores({"fact_ranks": {"-": 4}, "other_version_rank": 2}, [1, 5], 10)
    assert scores["recall@5"] == 1 and scores["recall@1"] == 0 and scores["mrr@10"] == 0.25
    assert scores["other_version@5"] == 1 and scores["other_version@1"] == 0
    assert scores["other_version_first@5"] == 1  # the other version's rule comes before the answer
    later = question_scores({"fact_ranks": {"-": 1}, "other_version_rank": 2}, [5], 10)
    assert later["other_version@5"] == 1 and later["other_version_first@5"] == 0
    none = question_scores({"fact_ranks": {"-": 1}, "other_version_rank": None}, [5], 10)
    assert none["other_version@5"] == 0
    assert "other_version@5" not in question_scores({"fact_ranks": {"-": 1}}, [5], 10)


def test_summarize_groups_and_counts():
    results = [
        {"category": "numeric", "fact_ranks": {"-": 1}},
        {"category": "numeric", "fact_ranks": {"-": None}},
        {"category": "version", "fact_ranks": {"-": 3}, "other_version_rank": 1},
        {"category": "no_answer", "fact_ranks": {}},
    ]
    summary = summarize(results, [1, 5], 10)
    assert list(summary) == ["all", "numeric", "version", "no_answer"]
    assert summary["all"]["n"] == 3 and summary["all"]["n_other_version"] == 1
    assert summary["numeric"]["recall@1"] == 0.5
    assert summary["version"]["other_version_first@5"] == 1
    assert summary["no_answer"]["n"] == 0 and "recall@1" not in summary["no_answer"]


def test_latency_percentiles():
    assert percentile([40, 10, 30, 20], 50) == 20 and percentile([40, 10, 30, 20], 95) == 40
    lat = latency([{"latency_ms": x} for x in (10.0, 20.0, 30.0, 40.0)])
    assert lat == {"n": 4, "p50": 20.0, "p95": 40.0, "mean": 25.0, "max": 40.0}
    assert latency([]) == {}
    steps = latency([{"latency_ms": 30.0, "stages_ms": {"retrieve": 10.0, "rerank": 20.0}},
                     {"latency_ms": 50.0, "stages_ms": {"retrieve": 20.0, "rerank": 30.0}}])["steps"]
    assert steps["rerank"] == {"p50": 20.0, "p95": 30.0, "mean": 25.0} and steps["retrieve"]["mean"] == 15.0
