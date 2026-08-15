"""Entry point: get every source into data/raw and write a manifest.

    uv run python -m h3rag.ingest.run

Local files are verified against their sha256, web pages are fetched through
the disk cache. Re-running is safe and makes no network requests once the
cache is filled; the summary line prints how many requests were made.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from h3rag.config import load_config
from h3rag.ingest import hota_doc, local_files
from h3rag.ingest.http_cache import CachedFetcher

CONFIG_PATH = "configs/ingest.yaml"


def main():
    cfg = load_config(CONFIG_PATH)
    entries = local_files.verify("fizmig", cfg["fizmig"])

    http = cfg["http"]
    fetcher = CachedFetcher(
        cache_dir=cfg["hota_doc"]["raw_dir"],
        user_agent=http["user_agent"],
        min_interval=http["min_interval_sec"],
        timeout=http["timeout_sec"],
        retries=http["retries"],
    )
    entries += hota_doc.fetch_pages(cfg["hota_doc"], fetcher)

    manifest = {
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "network_requests": fetcher.requests_made,
        "sources": entries,
    }
    out = Path(cfg["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for e in entries:
        print(f"{e['source']:<9} {e['key']:<18} {e['path']}")
    print(f"{len(entries)} sources, {fetcher.requests_made} network requests, manifest: {out}")


if __name__ == "__main__":
    main()
