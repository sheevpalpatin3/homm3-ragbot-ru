import re

from h3rag.chunk.cards import build_cards
from h3rag.chunk.fixed import chunk_document as fixed_chunks
from h3rag.chunk.structured import chunk_document, column_names
from h3rag.chunk.units import document_units
from h3rag.normalize.render import render_document
from h3rag.normalize.schema import Block, Document, TableRow

COLUMNS = ["Существо", "Ур", "Базовые параметры / Урон / мин.", "Базовые параметры / Здоровье",
           "Цена найма / Золото"]
PROSE = {"target_chars": 100, "max_chars": 160, "min_chars": 30, "breadcrumbs": True,
         "split_on_version": False, "split_before": []}


def make_doc(blocks, doc_id="fizmig:3.1/Существа_Замка", source="fizmig", versions=("SoD", "HotA")):
    d = Document(doc_id=doc_id, source=source, source_version="1", lang="ru", title="Существа Замка",
                 section_path=["III АРМИЯ", "3.1 Существа", "Существа Замка"], blocks=blocks)
    render_document(d)
    d.versions = list(versions)
    return d.to_dict()


def creature_table():
    return Block("table", page=169, columns=COLUMNS, rows=[
        TableRow(cells=["Ангел", "7", "50", "200", "3000"], entity="creature:angel"),
        TableRow(cells=["Архангел", "7", "50", "250", "5000"], entity="creature:archangel"),
        TableRow(cells=["[HotA] Сатир", "4", "6", "35", "300"], versions=["HotA"]),
    ])


def cfg(mode="rows", **prose):
    return {"prose": {**PROSE, **prose}, "tables": {"mode": mode, "max_chars": 2000}}


def covered(doc, chunks, start, end):
    """Every non-space character of text[start:end] is inside some chunk's sources."""
    spans = [(s["start"], s["end"]) for c in chunks for s in c["sources"] if s["doc_id"] == doc["doc_id"]]
    return all(doc["text"][i].isspace() or any(a <= i < b for a, b in spans) for i in range(start, end))


def test_units_know_where_every_table_row_is():
    doc = make_doc([Block("heading", "Существа Замка", 169, level=3), creature_table()])
    table = document_units(doc)[1]
    assert table.columns == COLUMNS
    assert [doc["text"][r.start:r.end] for r in table.rows][1] == "| Архангел | 7 | 50 | 250 | 5000 |"
    assert doc["text"][table.header[0]:table.header[1]].endswith("|---|---|---|---|---|")


def test_column_names_take_the_parent_of_a_vague_leaf():
    assert column_names(COLUMNS) == ["Существо", "Ур", "Урон мин.", "Здоровье", "Золото"]
    assert column_names(["Остаток / здоровья", "Коэффициент / М ат"]) == ["Остаток здоровья", "Коэффициент М ат"]


def test_a_row_chunk_names_its_values_and_points_at_its_line():
    doc = make_doc([Block("heading", "Существа Замка", 169, level=3), creature_table()])
    rows = [c for c in chunk_document(doc, cfg("rows")) if c["content_kind"] == "table_row"]
    arch = next(c for c in rows if "Архангел" in c["text"])
    assert arch["text"].splitlines()[0] == "FizMiG › III АРМИЯ › 3.1 Существа › Существа Замка"
    assert "Существо: Архангел; Ур: 7; Урон мин.: 50; Здоровье: 250; Золото: 5000" in arch["text"]
    src = arch["sources"][0]
    assert doc["text"][src["start"]:src["end"]] == "| Архангел | 7 | 50 | 250 | 5000 |"
    assert arch["entity"] == "creature:archangel" and arch["parent_id"] == "fizmig:3.1/Существа_Замка#t0"
    assert arch["versions"] == ["SoD", "HotA"]
    assert next(c for c in rows if "Сатир" in c["text"])["versions"] == ["HotA"]  # the row's own mark


def test_key_first_rows_open_with_their_name():
    doc = make_doc([Block("heading", "Существа Замка", 169, level=3), creature_table()])
    tables = {"mode": "rows", "row_format": "key_first"}
    arch = next(c for c in chunk_document(doc, {"prose": PROSE, "tables": tables}) if "Архангел" in c["text"])
    lines = arch["text"].splitlines()
    assert lines[0] == "Архангел — Существа Замка"
    assert lines[1].startswith("FizMiG › ") and "Здоровье: 250" in lines[-1]


def test_group_labels_name_a_header_group_once():
    doc = make_doc([Block("heading", "Существа Замка", 169, level=3), creature_table()])
    tables = {"mode": "rows", "group_labels": True}
    arch = next(c for c in chunk_document(doc, {"prose": PROSE, "tables": tables}) if "Архангел" in c["text"])
    assert ("Существо: Архангел; Ур: 7; Базовые параметры — Урон мин.: 50; Здоровье: 250; "
            "Цена найма — Золото: 5000") in arch["text"]


def test_a_list_table_is_chunked_in_groups_of_rows():
    rows = [TableRow(cells=[f"Объект {i}", f"+{i} к удаче"]) for i in range(30)]
    doc = make_doc([Block("table", page=5, columns=["Объект", "Свойства"], rows=rows)])
    lists = {"min_rows": 8, "max_median_chars": 60, "window_chars": 200}
    chunks = chunk_document(doc, {"prose": PROSE, "tables": {"mode": "rows", "lists": lists}})
    assert {c["content_kind"] for c in chunks} == {"table_rows"} and 1 < len(chunks) < 30
    assert all(c["parent_id"] == "fizmig:3.1/Существа_Замка#t0" for c in chunks)
    assert len([line for c in chunks for line in c["text"].splitlines() if line.startswith("Объект: ")]) == 30
    table = document_units(doc)[0]
    assert covered(doc, chunks, table.rows[0].start, table.rows[-1].end)
    short = chunk_document(make_doc([creature_table()]), {"prose": PROSE, "tables": {"mode": "rows", "lists": lists}})
    assert {c["content_kind"] for c in short} == {"table_row"}  # 3 rows: not a list


def test_whole_tables_split_into_windows_that_repeat_the_header():
    big = Block("table", page=1, columns=COLUMNS,
                rows=[TableRow(cells=[f"Существо {i}", "1", "2", "3", "40"]) for i in range(60)])
    doc = make_doc([big])
    chunks = chunk_document(doc, {"prose": PROSE, "tables": {"mode": "full", "max_chars": 500}})
    assert len(chunks) > 1 and all(c["content_kind"] == "table" for c in chunks)
    header = doc["text"][:doc["text"].index("\n|---")]
    assert all(header in c["text"] for c in chunks)
    rows_in = [line for c in chunks for line in c["text"].splitlines() if re.match(r"\| Существо \d+ \|", line)]
    assert len(rows_in) == 60  # every row once
    small = chunk_document(make_doc([creature_table()]), {"prose": PROSE, "tables": {"mode": "full", "max_chars": 2000}})
    assert len(small) == 1 and small[0]["chunk_id"].endswith("#t0")


def test_prose_is_packed_by_blocks_and_headings_open_chunks():
    paras = [Block("paragraph", f"Абзац {i}. " + "слово " * 8, 1) for i in range(6)]
    doc = make_doc([Block("heading", "Первый", 1, level=3)] + paras[:3]
                   + [Block("heading", "Второй", 1, level=3)] + paras[3:], doc_id="fizmig:1.1")
    chunks = chunk_document(doc, cfg())
    bodies = [c["text"].split("\n", 1)[1] for c in chunks]
    assert bodies[0].startswith("Первый")
    assert any(b.startswith("Второй") for b in bodies)
    for c in chunks:
        assert not c["text"].rstrip().endswith(("Первый", "Второй"))  # a heading is never left at the end
        s = c["sources"][0]
        assert s["end"] - s["start"] <= PROSE["max_chars"]
    for i in range(6):  # no block is cut in two
        assert sum(f"Абзац {i}." in b for b in bodies) == 1


def test_a_long_block_is_cut_at_sentences():
    text = " ".join(f"Предложение номер {i} про механику игры." for i in range(20))
    doc = make_doc([Block("paragraph", text, 1)], doc_id="fizmig:1.4")
    chunks = chunk_document(doc, cfg())
    assert len(chunks) > 3
    for c in chunks:
        s = c["sources"][0]
        piece = doc["text"][s["start"]:s["end"]]
        assert len(piece) <= PROSE["max_chars"] and piece.endswith(".") and piece[0].isupper()


def test_a_sub_item_chunk_carries_its_parent_line():
    items = "\n".join(["- Сняты некоторые ограничения на объекты карты:"]
                      + [f"  - Убрано ограничение номер {i} на количество объектов." for i in range(8)])
    doc = make_doc([Block("heading", "Редактор карт", None, level=2), Block("paragraph", items, None)],
                   doc_id="hota_doc:ru:map-editor", source="hota_doc", versions=("HotA",))
    chunks = chunk_document(doc, cfg())
    later = [c for c in chunks if "номер 7" in c["text"]][0]
    assert "- Сняты некоторые ограничения на объекты карты:" in later["text"]
    assert later["text"].splitlines()[0] == "HotA › III АРМИЯ › 3.1 Существа › Существа Замка"  # no [HotA] twice
    s = later["sources"][0]
    assert "Сняты" not in doc["text"][s["start"]:s["end"]]  # the context line is not a source


def test_split_before_keeps_each_card_in_one_chunk():
    blocks = []
    for name in ("Копейщик", "Грифон", "Ангел"):
        blocks += [Block("paragraph", "Уровень:", 1), Block("paragraph", f"1 {name} Урон:", 1),
                   Block("paragraph", "описание " * 12, 1), Block("paragraph", "Атака: 4 6 Защита: 5 5", 1)]
    rule = [{"doc_prefix": "fizmig:7.2/", "pattern": "^Уровень:$", "keep_together": True}]
    doc = make_doc(blocks, doc_id="fizmig:7.2/ЗАМОК")
    chunks = chunk_document(doc, cfg(split_before=rule, max_chars=400))
    assert len(chunks) == 3
    for c, name in zip(chunks, ("Копейщик", "Грифон", "Ангел")):
        assert name in c["text"] and "Атака: 4 6" in c["text"]


def test_split_on_version_gives_a_box_its_own_chunk():
    blocks = [Block("paragraph", "Некромантия поднимает 5%, 10% или 15% убитых.", 70),
              Block("box", "Некромантия поднимает 10%, 20% или 30% Скелетов.", 70, versions=["SoD"]),
              Block("paragraph", "Каждый Усилитель некромантии добавляет +5%.", 70)]
    doc = make_doc(blocks, doc_id="fizmig:1.6/НЕКРОМАНТИЯ")
    mixed = chunk_document(doc, cfg(target_chars=400, max_chars=600, min_chars=10))
    assert len(mixed) == 1 and mixed[0]["versions"] == ["SoD", "HotA"]
    split = chunk_document(doc, cfg(split_on_version=True, target_chars=400, max_chars=600, min_chars=10))
    assert [c["versions"] for c in split] == [["SoD", "HotA"], ["SoD"], ["SoD", "HotA"]]
    assert split[1]["text"].endswith("[SoD] Некромантия поднимает 10%, 20% или 30% Скелетов.")


def test_every_block_and_row_is_covered_by_some_chunk():
    blocks = [Block("heading", "Существа Замка", 169, level=3), Block("paragraph", "Вступление: " + "текст " * 30, 169),
              creature_table(), Block("footnote", "1 – В RoE самоцветы не нужны.", 169)]
    doc = make_doc(blocks)
    for mode in ("rows", "full", "both"):
        chunks = chunk_document(doc, cfg(mode))
        for unit in document_units(doc):
            if unit.kind == "table":
                assert all(covered(doc, chunks, r.start, r.end) for r in unit.rows), mode
            elif unit.kind != "heading":
                assert covered(doc, chunks, unit.start, unit.end), (mode, unit.kind)
        assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_fixed_chunks_have_sources_too():
    doc = make_doc([Block("paragraph", "а" * 2500, 5)], doc_id="fizmig:1.1")
    chunks = fixed_chunks(doc, size=1000, overlap=0)
    assert [(c["sources"][0]["start"], c["sources"][0]["end"]) for c in chunks] == [(0, 1000), (1000, 2000), (2000, 2500)]
    assert all(c["content_kind"] == "fixed" for c in chunks)


def test_a_card_has_every_name_and_points_at_its_row():
    doc = make_doc([creature_table()])
    units = {doc["doc_id"]: document_units(doc)}
    entities = [
        {"id": "creature:archangel", "type": "creature", "name": "Архангел", "en": "Archangel",
         "aliases": ["Архангел", "Archangel", "Архистратиг", "(нет в описании)", "-"], "versions": ["SoD", "HotA"]},
        {"id": "creature:nobody", "type": "creature", "name": "Никто", "en": "Nobody", "aliases": [], "versions": ["SoD"]},
    ]
    cards = build_cards([doc], units, entities, {})
    assert [c["chunk_id"] for c in cards] == ["card:creature:archangel"]  # no source, no card
    text = cards[0]["text"]
    assert text.startswith("Архангел (Archangel)\nсущество; версии: SoD, HotA\nДругие названия: Архистратиг\n")
    assert "Здоровье: 250" in text and "(нет в описании)" not in text
    src = cards[0]["sources"][0]
    assert doc["text"][src["start"]:src["end"]] == "| Архангел | 7 | 50 | 250 | 5000 |"


def test_cards_of_a_type_whose_home_table_moved_are_an_error():
    import pytest
    doc = make_doc([creature_table()], doc_id="fizmig:9.9/Существа_Замка")  # another edition, other numbers
    units = {doc["doc_id"]: document_units(doc)}
    entities = [{"id": "creature:archangel", "type": "creature", "name": "Архангел", "en": "Archangel", "aliases": [],
                 "versions": ["SoD", "HotA"]}]
    with pytest.raises(ValueError, match="creature.*fizmig:3.1/"):
        build_cards([doc], units, entities, {})


def test_a_hero_card_links_to_the_rows_its_specialty_points_at():
    creatures = make_doc([creature_table()])
    heroes = Block("table", page=20, columns=["Имя героя", "Специализация", "Заклинание"], rows=[
        TableRow(cells=["Ксерон", "Ангелы", "-"], entity="hero:xeron", refs={"Специализация": ["creature:angel"]})])
    hero_doc = make_doc([heroes], doc_id="fizmig:1.2/ЗАМОК._Рыцари")
    docs = [creatures, hero_doc]
    units = {d["doc_id"]: document_units(d) for d in docs}
    entities = [
        {"id": "hero:xeron", "type": "hero", "name": "Ксерон", "en": "Xeron", "aliases": [], "versions": ["SoD", "HotA"]},
        {"id": "creature:angel", "type": "creature", "name": "Ангел", "en": "Angel", "aliases": [], "versions": ["SoD", "HotA"]},
        {"id": "creature:archangel", "type": "creature", "name": "Архангел", "en": "Archangel", "aliases": [],
         "versions": ["SoD", "HotA"]},
    ]
    assert not [c for c in build_cards(docs, units, entities, {}) if c["content_kind"] == "card_links"]
    links = next(c for c in build_cards(docs, units, entities, {"links": True}) if c["content_kind"] == "card_links")
    assert links["chunk_id"] == "card:hero:xeron#links" and links["parent_id"] == "card:hero:xeron"
    lines = links["text"].splitlines()
    assert lines[0] == "Ксерон (Xeron) — Специализация" and lines[1] == "Специализация: Ангелы"
    assert lines[2].startswith("Ангел (Angel) — Существа Замка: Существо: Ангел;") and "Здоровье: 200" in lines[2]
    assert lines[3].startswith("Архангел (Archangel) — ") and "Здоровье: 250" in lines[3]  # the upgrade, same level
    quoted = [doc["text"][s["start"]:s["end"]] for s in links["sources"] for doc in docs if doc["doc_id"] == s["doc_id"]]
    assert quoted == ["| Ксерон | Ангелы | - |", "| Ангел | 7 | 50 | 200 | 3000 |", "| Архангел | 7 | 50 | 250 | 5000 |"]
    split = [c for c in build_cards(docs, units, entities, {"links": True, "link_split": True})
             if c["content_kind"] == "card_links"]
    assert [c["chunk_id"] for c in split] == ["card:hero:xeron#links0"]
    assert split[0]["text"].splitlines()[0] == "Ксерон (Xeron) — Специализация: Ангелы"


def test_a_specialty_brings_its_rule_and_where_the_rule_names_the_hero():
    creatures = make_doc([creature_table()])
    heroes = Block("table", page=20, columns=["Имя героя", "Специализация"], rows=[
        TableRow(cells=["Ксерон", "Ангелы"], entity="hero:xeron", refs={"Специализация": ["creature:angel"]}),
        TableRow(cells=["Риланд", "Ангелы"], entity="hero:ryland", refs={"Специализация": ["creature:angel"]}),
        TableRow(cells=["Мюллих", "Скорость"], entity="hero:mullich", refs={"Специализация": ["creature:angel"]})])
    hero_doc = make_doc([heroes], doc_id="fizmig:1.2/ЗАМОК._Рыцари")
    rule_doc = make_doc([
        Block("heading", "Специалисты по существам", 43, level=3),
        Block("paragraph", "В общем виде специализация повышает скорость профильного существа на 1.", 43),
        Block("box", "Общий бонус в SoD тоже +1 к скорости.", 43, versions=["SoD"]),
        Block("paragraph", "Далее таблица героев, подчиняющихся этим правилам.", 43),
        Block("table", page=43, columns=["Существа", "Атака / Защита", "Герои"],
              rows=[TableRow(cells=["Ангел Архангел", "1 / 2", "Роланд Ксерон 4-8"])]),
        Block("paragraph", "Ангелы Риланда", 44),
        Block("paragraph", "Без +1 к скорости: Риланд даёт ангелам +2 к атаке.", 44),
        Block("paragraph", "Прочее", 44),
        Block("paragraph", "Этот абзац о других героях.", 44),
    ], doc_id="fizmig:1.3/Специалисты_по_существам")
    rule_doc["title"] = "Специалисты по существам"
    docs = [creatures, hero_doc, rule_doc]
    units = {d["doc_id"]: document_units(d) for d in docs}
    entities = [
        {"id": "hero:xeron", "type": "hero", "name": "Ксерон", "en": "Xeron", "aliases": [], "versions": ["SoD", "HotA"]},
        {"id": "hero:ryland", "type": "hero", "name": "Риланд", "en": "Ryland", "aliases": ["Роланд"],
         "versions": ["SoD", "HotA"]},
        {"id": "hero:mullich", "type": "hero", "name": "Мюллих", "en": "Mullich", "aliases": [], "versions": ["SoD", "HotA"]},
        {"id": "creature:angel", "type": "creature", "name": "Ангел", "en": "Angel", "aliases": [], "versions": ["SoD", "HotA"]},
    ]
    card = {"links": True, "rules": {"Специализация": {"creature": "fizmig:1.3/Специалисты_по_существам"}},
            "rule_names": "Герои"}
    links = {c["chunk_id"]: c for c in build_cards(docs, units, entities, card) if c["content_kind"] == "card_links"}
    xeron = links["card:hero:xeron#links"]["text"].splitlines()
    assert xeron[4:8] == ["Правило — Специалисты по существам, стр. 43:",  # a block a line, the [SoD] box too
                          "В общем виде специализация повышает скорость профильного существа на 1.",
                          "[SoD] Общий бонус в SoD тоже +1 к скорости.",
                          "Далее таблица героев, подчиняющихся этим правилам."]
    # the hero's row under the table's caption (here already in the rule), whole column names
    assert xeron[8:] == ["Ксерон (Xeron) — Специалисты по существам, стр. 43:",
                         "Существа: Ангел Архангел; Атака / Защита: 1 / 2; Герои: Роланд Ксерон 4-8"]
    # the own name before an alias (Роланд is another hero's), in any case, with its entry up to the next title
    ryland = links["card:hero:ryland#links"]["text"].splitlines()
    assert ryland[8:] == ["Риланд (Ryland) — Специалисты по существам, стр. 44:", "Ангелы Риланда",
                          "Без +1 к скорости: Риланд даёт ангелам +2 к атаке."]
    quoted = [rule_doc["text"][s["start"]:s["end"]] for s in links["card:hero:ryland#links"]["sources"]
              if s["doc_id"] == rule_doc["doc_id"]]
    assert quoted[-2:] == ["Ангелы Риланда", "Без +1 к скорости: Риланд даёт ангелам +2 к атаке."]
    without = [c for c in build_cards(docs, units, entities, {"links": True}) if c["content_kind"] == "card_links"]
    assert all("Правило" not in c["text"] for c in without)
    # with rule_card the rule is a chunk of its own, and the link card is the one without rules
    apart = {c["chunk_id"]: c for c in build_cards(docs, units, entities, {**card, "rule_card": True})}
    assert [apart[c["chunk_id"]]["text"] for c in without] == [c["text"] for c in without]
    rule = apart["card:hero:xeron#rule"]
    assert rule["content_kind"] == "card_rule"
    assert rule["text"].splitlines() == ["Ксерон (Xeron) — Специализация: Ангелы"] + xeron[4:]
    assert rule["sources"][1:] == links["card:hero:xeron#links"]["sources"][-len(rule["sources"]) + 1:]
    # with rule_named, no rule for a hero the rule's document does not name: his link went wrong
    assert apart["card:hero:mullich#rule"]["text"].splitlines()[1] == "Правило — Специалисты по существам, стр. 43:"
    named = {c["chunk_id"] for c in build_cards(docs, units, entities, {**card, "rule_card": True, "rule_named": True})}
    assert "card:hero:xeron#rule" in named and "card:hero:mullich#rule" not in named
