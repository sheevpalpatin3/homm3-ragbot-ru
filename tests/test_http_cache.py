import json

import httpx
import pytest

from h3rag.ingest.http_cache import CachedFetcher


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 3))
        self.now += seconds


def make_fetcher(tmp_path, handler, clock=None, retries=2):
    clock = clock or FakeClock()
    client = httpx.Client(transport=httpx.MockTransport(handler), headers={"User-Agent": "test-agent/1.0"})
    return CachedFetcher(tmp_path, "unused", min_interval=2.0, retries=retries, backoff=2.0,
                         client=client, sleep=clock.sleep, clock=clock.time), clock


def test_second_fetch_reads_the_disk_cache(tmp_path):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text="<title>Doc</title>hello")

    fetcher, _ = make_fetcher(tmp_path, handler)
    first = fetcher.fetch("page", "https://example.test/doc", lambda raw: {"title": "Doc"})
    second = fetcher.fetch("page", "https://example.test/doc")
    assert len(seen) == 1 and fetcher.requests_made == 1
    assert first == second
    assert first["raw"].endswith("hello") and first["title"] == "Doc"
    assert seen[0].headers["User-Agent"] == "test-agent/1.0"
    saved = json.loads((tmp_path / "page.json").read_text(encoding="utf-8"))
    assert set(saved) >= {"url", "fetched_at", "raw", "title"}


def test_requests_are_spaced_out(tmp_path):
    fetcher, clock = make_fetcher(tmp_path, lambda r: httpx.Response(200, text="x"))
    fetcher.fetch("a", "https://example.test/a")
    fetcher.fetch("b", "https://example.test/b")
    assert clock.sleeps == [2.0]


def test_transient_errors_are_retried_with_backoff(tmp_path):
    answers = iter([503, 503, 200])

    def handler(request):
        return httpx.Response(next(answers), text="ok")

    fetcher, clock = make_fetcher(tmp_path, handler)
    record = fetcher.fetch("p", "https://example.test/p")
    assert record["raw"] == "ok" and fetcher.requests_made == 3
    assert 1.0 in clock.sleeps and 2.0 in clock.sleeps  # backoff 2**0, 2**1 (plus spacing)


def test_permanent_error_is_raised_and_nothing_is_cached(tmp_path):
    fetcher, _ = make_fetcher(tmp_path, lambda r: httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        fetcher.fetch("missing", "https://example.test/missing")
    assert not (tmp_path / "missing.json").exists()
