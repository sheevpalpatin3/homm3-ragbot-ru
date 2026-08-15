from types import SimpleNamespace

from h3rag.normalize.fizmig_pdf import SectionIndex, read_toc, split_title
from h3rag.normalize.schema import Block


class FakePdf:
    def __init__(self, toc):
        self._toc = toc

    def get_toc(self, simple=False):
        return self._toc


def entry(level, title, page, y):
    return [level, title, page, {"kind": 1, "to": SimpleNamespace(y=y)}]


TOC = [
    entry(1, "Содержание", 3, 50),
    entry(1, "I ГЕРОИ", 5, 25),
    entry(2, "1.4 Удача и боевой дух", 53, 36),
    entry(3, "УДАЧА", 53, 246),
    entry(2, "10.9 Современные функции в игре", 704, 30),
    entry(3, "11. АРЕНА", 712, 40),
    entry(3, "12. ПЛАГИН", 713, 40),
    entry(3, "УДАЧА", 714, 40),
]


def test_doc_ids_from_numbers_and_titles():
    nodes = read_toc(FakePdf(TOC), {"Содержание"})
    ids = [n.doc_id for n in nodes]
    assert ids == [
        "fizmig:", "fizmig:1", "fizmig:1.4", "fizmig:1.4/УДАЧА",
        "fizmig:10.9", "fizmig:10.9/11._АРЕНА", "fizmig:10.9/12._ПЛАГИН", "fizmig:10.9/УДАЧА",
    ]
    assert nodes[0].skip and not nodes[1].skip
    assert nodes[3].path == ["I ГЕРОИ", "1.4 Удача и боевой дух", "УДАЧА"]


def test_section_index_cuts_a_page_at_the_heading():
    nodes = read_toc(FakePdf(TOC), set())
    index = SectionIndex(nodes)
    assert index.find(53, 100).title == "1.4 Удача и боевой дух"
    assert index.find(53, 246).title == "УДАЧА"
    assert index.find(53, 243).title == "УДАЧА"  # within the tolerance above the heading
    assert index.find(53, 230).title == "1.4 Удача и боевой дух"
    assert index.find(1, 10) is None  # cover page: before any entry


def test_title_stuck_to_the_first_paragraph_is_cut_off():
    blocks = [Block("paragraph", "Прочие специалисты Единственным героем...", 52)]
    out = split_title(blocks, "Прочие специалисты")
    assert [b.type for b in out] == ["heading", "paragraph"]
    assert out[1].text == "Единственным героем..."
    only_title = split_title([Block("paragraph", "Таблица героев", 36)], "Таблица героев")
    assert [b.type for b in only_title] == ["heading"]
