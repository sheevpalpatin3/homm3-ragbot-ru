"""Checks against the real sources. Skipped when the files are not on disk.

The FizMiG PDF is not in git (licensing), so these run only on a machine where
`make ingest` has put the sources in data/raw.
"""
import json
from pathlib import Path

import pytest

from h3rag.config import load_config
from h3rag.jsonl import read_jsonl

NCFG = load_config("configs/normalize.yaml")
PDF = Path(NCFG["fizmig"]["pdf"])
NORMALIZED = Path("data/normalized")

needs_pdf = pytest.mark.skipif(not PDF.exists(), reason="FizMiG PDF not in data/raw")
needs_normalized = pytest.mark.skipif(not (NORMALIZED / "manifest.json").exists(), reason="run make normalize first")


@pytest.fixture(scope="module")
def creature_pages():
    from h3rag.normalize.fizmig_pdf import parse_pdf, settings_from_config
    cfg = NCFG["fizmig"]
    docs, _ = parse_pdf(cfg["pdf"], settings_from_config(cfg), cfg["source_version"],
                        cfg["skip_titles"], pages=[53, 169, 170])
    return {d.doc_id: d for d in docs}


@needs_pdf
def test_creature_table_row_is_clean(creature_pages):
    doc = creature_pages["fizmig:3.1/Существа_Замка"]
    table = next(b for b in doc.blocks if b.type == "table")
    health = next(i for i, c in enumerate(table.columns) if c.endswith("Здоровье"))
    level = table.columns.index("Ур")
    row = next(r for r in table.rows if r.cells[0] == "Архангел")
    assert row.cells[health] == "250"
    assert row.cells[level] == "7"  # filled down from the merged cell shared with Ангел
    assert table.columns[0] == "Существо"


@needs_pdf
def test_version_marks_from_icons_and_boxes(creature_pages):
    doc = creature_pages["fizmig:1.4/УДАЧА"]
    boxes = [b for b in doc.blocks if b.type == "box"]
    assert boxes and boxes[0].versions == ["SoD"]
    assert "Отрицательная удача не реализована" in boxes[0].text
    table = next(b for b in doc.blocks if b.type == "table")
    marked = [r for r in table.rows if r.versions == ["HotA"]]
    assert [r.cells[0] for r in marked] == ["[HotA] -1", "[HotA] -2", "[HotA] -3"]


@needs_normalized
def test_metadata_acceptance_numbers():
    manifest = json.loads((NORMALIZED / "manifest.json").read_text(encoding="utf-8"))
    for source in ("fizmig", "hota_doc"):
        assert manifest["sources"][source]["unknown_type_share"] < 0.10
    assert manifest["entities"]["count"] > 500


@needs_normalized
def test_every_span_points_into_its_text():
    for doc in read_jsonl(NORMALIZED / "fizmig.jsonl"):
        for span in doc["spans"]:
            assert 0 <= span["start"] < span["end"] <= len(doc["text"])
            assert doc["text"][span["start"]:span["end"]].strip()


@needs_normalized
def test_glossary_gives_aliases_across_languages():
    entities = {e["id"]: e for e in read_jsonl(NORMALIZED / "entities.jsonl")}
    haspid = entities["creature:haspid"]
    assert haspid["name"] == "Аспид" and "Haspid" in haspid["aliases"]
    assert haspid["versions"] == ["HotA"]
    assert "Archangel" in entities["creature:archangel"]["aliases"]


@needs_normalized
def test_structured_chunks_cover_the_corpus_and_every_golden_fact():
    from h3rag.chunk.run import CONFIG_PATH, make_chunks
    from h3rag.chunk.units import document_units
    from h3rag.evaluation.labels import SourceIndex, relevant_chunks

    cfg = load_config(CONFIG_PATH)
    docs = [d for path in cfg["inputs"] for d in read_jsonl(path)]
    texts = {d["doc_id"]: d["text"] for d in docs}
    questions = load_config("eval/golden/questions.yaml")["questions"]
    for variant in ("struct_rows", "struct_full"):
        chunks = make_chunks(cfg, variant)
        index = SourceIndex(chunks)
        for doc in docs:
            for unit in document_units(doc):
                parts = unit.rows if unit.kind == "table" else [] if unit.kind == "heading" else [unit]
                for part in parts:
                    assert index.overlapping(doc["doc_id"], part.start, part.end), (variant, doc["doc_id"])
        for q in questions:
            for fact, ids in relevant_chunks(q, texts, index).items():
                assert ids, (variant, q["id"], fact)
    rows = make_chunks(cfg, "struct_rows")
    arch = next(c for c in rows if c["entity"] == "creature:archangel" and c["doc_id"] == "fizmig:3.1/Существа_Замка")
    assert "Здоровье: 250" in arch["text"]


@needs_normalized
def test_eval_labels_fit_the_real_golden_set():
    from h3rag.chunk.run import CONFIG_PATH, make_chunks
    from h3rag.evaluation.labels import label_questions

    cfg = load_config(CONFIG_PATH)
    texts = {d["doc_id"]: d["text"] for path in cfg["inputs"] for d in read_jsonl(path)}
    questions = load_config("eval/golden/questions.yaml")["questions"]
    chunks = make_chunks(cfg, "fixed_1000")
    labels = label_questions(questions, texts, chunks)  # raises on any broken label
    with_other = {q["id"] for q in questions if q.get("other_version_evidence")}
    assert {qid for qid, label in labels.items() if label["other_version"] is not None} == with_other
    assert sum(not label["facts"] for label in labels.values()) == sum(q["category"] == "no_answer" for q in questions)
    synthetic = load_config("eval/golden/synthetic.yaml")["questions"]  # every question has its facts
    assert all(label["facts"] for label in label_questions(synthetic, texts, chunks).values())
