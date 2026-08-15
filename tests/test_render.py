from h3rag.normalize.render import render_document
from h3rag.normalize.schema import Block, Document, TableRow


def doc_with(blocks):
    return Document("t:1", "t", "1", "ru", "Title", ["Title"], blocks=blocks)


def test_spans_point_back_into_text():
    d = render_document(doc_with([
        Block("heading", "УДАЧА", page=53, level=3),
        Block("paragraph", "Общий текст.", page=53),
        Block("box", "Только SoD.", page=53, versions=["SoD"]),
    ]))
    for span in d.spans:
        assert d.text[span["start"]:span["end"]]
    box = d.spans[2]
    assert d.text[box["start"]:box["end"]] == "[SoD] Только SoD."
    assert box["versions"] == ["SoD"] and box["page"] == 53


def test_table_renders_as_markdown():
    table = Block("table", page=169, columns=["Существо", "Здоровье"],
                  rows=[TableRow(["Архангел", "250"])])
    d = render_document(doc_with([table]))
    assert d.text.splitlines() == ["| Существо | Здоровье |", "|---|---|", "| Архангел | 250 |"]


def test_empty_blocks_are_skipped():
    d = render_document(doc_with([Block("paragraph", "  "), Block("paragraph", "x")]))
    assert d.text == "x" and len(d.spans) == 1


def test_document_round_trips_through_dict():
    d = render_document(doc_with([Block("table", columns=["a"], rows=[TableRow(["1"], ["HotA"], "e:1")])]))
    again = Document.from_dict(d.to_dict())
    assert again.blocks[0].rows[0].entity == "e:1"
    assert again.to_dict() == d.to_dict()
