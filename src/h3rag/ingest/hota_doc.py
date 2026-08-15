"""Download the HotA documentation pages (English and Russian) into the raw cache."""
import re
from html import unescape

TITLE = re.compile(r"<title>(.*?)</title>", re.S | re.I)


def describe(lang):
    def _describe(raw):
        m = TITLE.search(raw)
        return {"title": unescape(m.group(1)).strip() if m else None, "lang": lang}
    return _describe


def fetch_pages(cfg, fetcher):
    """Fetch every configured page; returns manifest entries."""
    entries = []
    for page in cfg["pages"]:
        record = fetcher.fetch(page["key"], page["url"], describe(page["lang"]))
        path = fetcher.path_for(page["key"])
        entries.append({
            "source": "hota_doc",
            "key": page["key"],
            "path": path.as_posix(),
            "url": record["url"],
            "lang": page["lang"],
            "title": record.get("title"),
            "fetched_at": record["fetched_at"],
            "chars": len(record["raw"]),
        })
    return entries
