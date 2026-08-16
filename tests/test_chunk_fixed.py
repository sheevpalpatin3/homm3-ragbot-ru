from h3rag.chunk.fixed import chunk_document, chunk_versions


def doc(text, spans, versions=("SoD", "HotA")):
    return {"doc_id": "d:1", "source": "t", "source_version": "1", "lang": "ru", "title": "T",
            "section_path": ["T"], "url": None, "entity_type": "mechanic", "entity_name": None,
            "aliases": [], "versions": list(versions), "text": text, "spans": spans}


def test_offsets_page_and_no_duplicate_tail():
    text = "a" * 1500
    d = doc(text, [{"start": 0, "end": 700, "page": 10, "versions": []},
                   {"start": 702, "end": 1500, "page": 11, "versions": []}])
    chunks = chunk_document(d, size=800, overlap=80)
    assert [(c["char_start"], c["char_end"]) for c in chunks] == [(0, 800), (720, 1500)]
    assert [c["page"] for c in chunks] == [10, 11]
    for c in chunks:
        assert text[c["char_start"]:c["char_end"]] == c["text"]


def test_chunk_of_one_marked_block_gets_that_version():
    d = doc("x" * 30, [{"start": 0, "end": 10, "page": 1, "versions": []},
                       {"start": 12, "end": 30, "page": 1, "versions": ["SoD"]}])
    assert chunk_versions(d, 12, 30) == ["SoD"]
    assert chunk_versions(d, 0, 30) == ["SoD", "HotA"]  # mixed with common text


def test_page_records_still_work():
    page = {"doc_id": "fizmig:p169", "source": "fizmig", "source_version": "2.94", "page": 169, "text": "b" * 1200}
    chunks = chunk_document(page, size=1000, overlap=0)
    assert [c["page"] for c in chunks] == [169, 169]
    assert chunks[0]["chunk_id"] == "fizmig:p169#c0" and chunks[0]["versions"] == []
