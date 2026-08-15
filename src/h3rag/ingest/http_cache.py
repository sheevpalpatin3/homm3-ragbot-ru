"""Polite HTTP fetching with an on-disk cache.

One User-Agent that says who is asking, a minimum pause between requests,
retries with exponential backoff on transient errors, and one JSON file per
page on disk. A page that is already on disk is read from there: a second run
makes no network requests at all.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

RETRY_STATUS = {429, 500, 502, 503, 504}


class RetryableStatus(Exception):
    pass


class CachedFetcher:
    def __init__(self, cache_dir, user_agent, min_interval=2.0, timeout=30.0, retries=3,
                 backoff=2.0, client=None, sleep=time.sleep, clock=time.monotonic):
        self.cache_dir = Path(cache_dir)
        self.min_interval = min_interval
        self.retries = retries
        self.backoff = backoff
        self.sleep = sleep
        self.clock = clock
        self.client = client or httpx.Client(
            headers={"User-Agent": user_agent}, timeout=timeout, follow_redirects=True
        )
        self.requests_made = 0
        self._last_request = None

    def path_for(self, key):
        return self.cache_dir / f"{key}.json"

    def fetch(self, key, url, describe=None):
        """Return the cached record for `key`, downloading `url` only if it is missing.

        `describe(raw_text) -> dict` adds fields such as the page title.
        """
        path = self.path_for(key)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        record = self._download(url)
        if describe:
            record.update(describe(record["raw"]))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)  # atomic: an interrupted run never leaves half a file
        return record

    def _wait(self):
        if self._last_request is not None:
            elapsed = self.clock() - self._last_request
            if elapsed < self.min_interval:
                self.sleep(self.min_interval - elapsed)
        self._last_request = self.clock()

    def _download(self, url):
        for attempt in range(self.retries + 1):
            self._wait()
            try:
                self.requests_made += 1
                resp = self.client.get(url)
                if resp.status_code in RETRY_STATUS:
                    raise RetryableStatus(f"HTTP {resp.status_code} for {url}")
                resp.raise_for_status()
                return {
                    "url": str(resp.url),
                    "status": resp.status_code,
                    "content_type": resp.headers.get("content-type"),
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "raw": resp.text,
                }
            except (httpx.TransportError, RetryableStatus):
                if attempt == self.retries:
                    raise
                self.sleep(self.backoff ** attempt)
