from h3rag.normalize.hota_html import parse_pages

EN = """<html><body><article>
<h1>Documentation</h1>
<h2 id="cove">Cove</h2>
<h3 id="cove/units">Units</h3>
<h4 id="cove/units/haspid">Haspid</h4>
<ul><li>Health: <span><strong>300</strong></span>.</li>
<li>Abilities.<ul><li>Poisonous.</li></ul></li></ul>
<h2 id="introduction">Introduction</h2>
<p>HotA is an add-on.</p>
</article></body></html>"""

RU = """<html><body><article>
<h1>Документация</h1>
<h2 id="причал">Причал</h2>
<h3 id="причал/существа">Существа</h3>
<h4 id="причал/существа/аспид">Аспид</h4>
<ul><li>Здоровье: <strong>300</strong>.</li></ul>
<h2 id="введение">Введение</h2>
<p>HotA — дополнение.</p>
</article></body></html>"""


def records():
    en = {"raw": EN, "url": "https://h3hota.com/en/documentation", "lang": "en", "fetched_at": "2026-10-17T00:00:00"}
    ru = {"raw": RU, "url": "https://h3hota.com/ru/documentation", "lang": "ru", "fetched_at": "2026-10-17T00:00:00"}
    return en, ru


def test_languages_share_the_english_id_path():
    docs = {d.doc_id: d for d in parse_pages(*records())}
    assert set(docs) == {
        "hota_doc:en:cove/units/haspid", "hota_doc:ru:cove/units/haspid",
        "hota_doc:en:introduction", "hota_doc:ru:introduction",
    }
    ru = docs["hota_doc:ru:cove/units/haspid"]
    assert ru.title == "Аспид" and ru.section_path == ["Причал", "Существа", "Аспид"]
    assert ru.url.endswith("#причал/существа/аспид")


def test_headings_without_content_are_dropped():
    ids = [d.doc_id for d in parse_pages(*records())]
    assert "hota_doc:en:cove" not in ids and "hota_doc:en:cove/units" not in ids


def test_inline_markup_and_nested_lists():
    doc = next(d for d in parse_pages(*records()) if d.doc_id == "hota_doc:en:cove/units/haspid")
    assert "- Health: 300." in doc.text
    assert "\n  - Poisonous." in doc.text
    assert doc.source_version == "2026-10-17"
