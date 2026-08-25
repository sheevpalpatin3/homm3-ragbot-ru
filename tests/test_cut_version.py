from h3rag.generate.versions import cut_version
from h3rag.retrieve.dedup import Taken, dedup, repeats

PROSE = "FizMiG › A › B\n[SoD] Блок SoD.\nВторая строка блока SoD.\n\nОбщий блок.\n\n[HotA] Блок HotA."
TABLE = ("| Имя героя | Армия |\n|---|---|\n| [HotA] Беатрис | 10-20 / [SoD] 2-3 |\n"
         "| Оррин | 10-20 / [SoD] 2-3 |")


def test_a_block_of_the_other_version_goes_whole_up_to_the_blank_line():
    assert cut_version(PROSE, "HotA") == "FizMiG › A › B\n\nОбщий блок.\n\n[HotA] Блок HotA."
    assert cut_version(PROSE, "SoD") == "FizMiG › A › B\n[SoD] Блок SoD.\nВторая строка блока SoD.\n\nОбщий блок.\n"
    assert cut_version(PROSE, None) == PROSE and cut_version(PROSE, "any") == PROSE


def test_a_row_of_the_other_version_goes_whole_a_marked_part_of_a_cell_goes_to_the_cell_end():
    assert cut_version(TABLE, "SoD") == "| Имя героя | Армия |\n|---|---|\n| Оррин | 10-20 / [SoD] 2-3 |"
    assert cut_version(TABLE, "HotA") == ("| Имя героя | Армия |\n|---|---|\n| [HotA] Беатрис | 10-20 / |\n"
                                          "| Оррин | 10-20 / |")
    # a row with a cell of each version keeps the asked one's
    assert cut_version("[HotA] Песок: дюна | [SoD] Холмы", "SoD") == " | [SoD] Холмы"
    assert cut_version("[HotA] Песок: дюна | [SoD] Холмы", "HotA") == "[HotA] Песок: дюна |"


def test_in_a_card_line_a_marked_part_goes_to_the_next_field_or_mark():
    line = "Вторичные навыки: Доспехи Помехи [SoD] Сопротивление; Запас хода: 1560"
    assert cut_version(line, "HotA") == "Вторичные навыки: Доспехи Помехи; Запас хода: 1560"
    assert cut_version(line, "SoD") == line  # the unmarked text is HotA's, but what [SoD] replaces is not written
    assert cut_version("X [HotA] Z [SoD] Y", "SoD") == "X [SoD] Y"
    assert cut_version("X [HotA] Z [SoD] Y", "HotA") == "X [HotA] Z"


def test_dedup_passes_over_a_source_mostly_inside_one_taken_before():
    words = " ".join(f"слово{i}" for i in range(40))
    hits = [(1.0, {"text": words}), (0.9, {"text": words[:200]}), (0.8, {"text": "другой текст о другом совсем"}),
            (0.7, {"text": "ещё один текст без повторов здесь"})]
    out = dedup(hits, window=2, threshold=0.5)
    assert [h[0] for h in out] == [1.0, 0.8, 0.9, 0.7]  # the repeat goes after the taken ones, then the rest
    assert [h[0] for h in dedup(hits, window=2, threshold=1.01)] == [1.0, 0.9, 0.8, 0.7]
    assert repeats([h[1]["text"] for h in hits], 0.5) == [(0, 1)]


def test_taken_refuses_a_repeat_of_what_it_started_with_or_took():
    words = " ".join(f"слово{i}" for i in range(40))
    taken = Taken(0.5, [words])  # the agent starts with the sources shown
    assert not taken.take(words[:200])  # inside one shown: passed over, and not taken either
    assert taken.take("другой текст о другом совсем")
    assert not taken.take("другой текст о другом совсем")  # inside one taken since
    assert len(taken.seen) == 2
