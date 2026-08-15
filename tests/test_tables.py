from h3rag.normalize.tables import Cell, build_table, header_row_count


def c(text, x0, x1, y0, y1, bold=False, marks=None):
    return Cell(text, x0, x1, y0, y1, bold, marks or [])


def creature_table():
    """Two-level header ("Урон" split into мин./макс.), a base creature and its
    upgrade sharing a vertically merged level cell."""
    header = [
        [c("Существо", 0, 100, 0, 30, True), c("Ур", 100, 130, 0, 30, True),
         c("Урон", 130, 230, 0, 15, True), c("Здоровье", 230, 300, 0, 30, True)],
        [c("мин.", 130, 180, 15, 30), c("макс.", 180, 230, 15, 30)],
    ]
    # the level cell of the angel spans both rows (y 30..60)
    body = [
        [c("Ангел", 0, 100, 30, 45), c("7", 100, 130, 30, 60), c("50", 125, 175, 30, 45),
         c("50", 185, 225, 30, 45), c("200", 235, 295, 30, 45)],
        [c("Архангел", 0, 100, 45, 60), c("50", 125, 175, 45, 60), c("50", 185, 225, 45, 60),
         c("250", 235, 295, 45, 60)],
    ]
    return header + body


def test_header_rows_include_subheader():
    assert header_row_count(creature_table()) == 2


def test_columns_are_matched_by_geometry():
    result = build_table(creature_table())
    assert result.columns == ["Существо", "Ур", "Урон / мин.", "Урон / макс.", "Здоровье"]
    assert result.rows[0].cells == ["Ангел", "7", "50", "50", "200"]


def test_vertically_merged_cell_fills_the_next_record():
    result = build_table(creature_table())
    assert result.rows[1].cells == ["Архангел", "7", "50", "50", "250"]


def test_nested_sub_rows_become_one_record():
    """A hero record: name cell spans three troop sub-rows."""
    rows = [
        [c("Имя", 0, 100, 0, 10, True), c("Армия", 100, 200, 0, 10, True)],
        [c("Оррин", 0, 100, 10, 40), c("10-20", 100, 200, 10, 20)],
        [c("4-7", 100, 200, 20, 30)],
        [c("2-3", 100, 200, 30, 40, marks=["SoD"])],
        [c("Валеска", 0, 100, 40, 50), c("4-7", 100, 200, 40, 50)],
    ]
    result = build_table(rows)
    assert [r.cells for r in result.rows] == [
        ["Оррин", "10-20 / 4-7 / [SoD] 2-3"],
        ["Валеска", "4-7"],
    ]


def test_wrapped_name_is_joined_with_a_space():
    rows = [
        [c("Существо", 0, 100, 0, 10, True), c("Атака", 100, 200, 0, 10, True)],
        [c("Искусный", 0, 100, 10, 20), c("6", 100, 200, 10, 30)],
        [c("арбалетчик", 0, 100, 20, 30)],
    ]
    result = build_table(rows)
    assert result.rows[0].cells == ["Искусный арбалетчик", "6"]


def test_full_width_row_is_a_note():
    rows = [
        [c("A", 0, 100, 0, 10, True), c("B", 100, 200, 0, 10, True)],
        [c("x", 0, 100, 10, 20), c("1", 100, 200, 10, 20)],
        [c("1 – a footnote under the table", 0, 200, 20, 30)],
    ]
    result = build_table(rows)
    assert len(result.rows) == 1
    assert result.notes == ["1 – a footnote under the table"]


def test_one_column_frame_is_not_a_table():
    rows = [
        [c("Some boxed prose that happens to have a border.", 0, 300, 0, 10)],
        [c("More of the same prose.", 0, 300, 10, 20)],
    ]
    assert build_table(rows).fake


def test_row_version_comes_from_the_key_cell_mark():
    rows = [
        [c("Существо", 0, 100, 0, 10, True), c("Ур", 100, 200, 0, 10, True)],
        [c("Фангарм", 0, 100, 10, 20, marks=["HotA"]), c("6", 100, 200, 10, 20)],
    ]
    row = build_table(rows).rows[0]
    assert row.cells[0] == "[HotA] Фангарм"
    assert row.versions == ["HotA"]


def test_continuation_fragment_uses_inherited_columns():
    first = build_table(creature_table())
    fragment = [[c("Копейщик", 0, 100, 0, 15), c("1", 100, 130, 0, 15), c("1", 125, 175, 0, 15),
                 c("3", 185, 225, 0, 15), c("10", 235, 295, 0, 15)]]
    cont = build_table(fragment, leaves=first.leaves)
    assert cont.rows[0].cells == ["Копейщик", "1", "1", "3", "10"]


def test_wrapped_name_fragments_with_copied_numbers_are_glued():
    """The numeric cells span the name's wrapped lines, so every fragment of
    'Элементаль шторма (Штормовой элементаль)' comes with the same numbers."""
    header = [[c("Существо", 0, 100, 0, 10, True), c("Здоровье", 100, 150, 0, 10, True),
               c("AI", 150, 200, 0, 10, True)]]
    body = [
        [c("Ифрит-султан", 0, 100, 10, 20), c("90", 100, 150, 10, 30), c("2343", 150, 200, 10, 20)],
        [c("(Султан-ифрит)", 0, 100, 20, 30), c("[SoD] 1848", 150, 200, 20, 30)],
        [c("Элементаль", 0, 100, 30, 40), c("25", 100, 150, 30, 70), c("486", 150, 200, 30, 70)],
        [c("шторма", 0, 100, 40, 50)],
        [c("(Штормовой", 0, 100, 50, 60)],
        [c("элементаль)", 0, 100, 60, 70)],
    ]
    rows = [r.cells for r in build_table(header + body).rows]
    assert rows == [
        ["Ифрит-султан (Султан-ифрит)", "90", "2343 / [SoD] 1848"],
        ["Элементаль шторма (Штормовой элементаль)", "25", "486"],
    ]
