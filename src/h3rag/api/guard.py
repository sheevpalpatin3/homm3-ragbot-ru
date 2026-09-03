"""What a public demo needs before strangers reach it: an access code and limits on the calls.

Settings come from the environment (docker compose passes them):
    H3RAG_ACCESS_CODE       the code friends type once on the page; unset: no code (a local run)
    H3RAG_ASKS_PER_MIN      answers a client may ask for in a minute (default 6)
    H3RAG_DAILY_ASKS        answers a day for everyone together (default 300, about $2 at list price);
                            an answer from the cache costs nothing and is not counted
    H3RAG_SEARCHES_PER_MIN  searches a client may run in a minute (default 30)
A client is its address as the tunnel or a proxy reports it, else the socket's:
CF-Connecting-IP (Cloudflare sets it itself, over whatever the visitor sent), or
the last address of X-Forwarded-For, the one the nearest proxy added — the
first ones are the visitor's own words, and a new one per request would be a new
client per request. The counters live in memory: one process, reset on restart.
"""
import hmac
import os
import threading
import time
from collections import defaultdict, deque
from datetime import date


def _int(name, default):
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


def client_of(request):
    """The address a request comes from, as the tunnel in front of the app sees it."""
    forwarded = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[-1].strip() or (request.client.host if request.client else "unknown")


MAX_CLIENTS = 4096  # past this many counters, those with no call in the last minute are dropped


class Guard:
    def __init__(self, access_code=None, asks_per_minute=6, asks_per_day=300, searches_per_minute=30,
                 clock=time.time, today=date.today):
        self.access_code = access_code or None
        self.limits = {"ask": asks_per_minute, "search": searches_per_minute}
        self.asks_per_day = asks_per_day
        self.clock, self.today = clock, today
        self.lock = threading.Lock()
        self.recent = defaultdict(deque)  # (kind, client) -> times of the last minute
        self.day, self.asked = today(), 0

    @classmethod
    def from_env(cls):
        return cls(os.environ.get("H3RAG_ACCESS_CODE"), _int("H3RAG_ASKS_PER_MIN", 6),
                   _int("H3RAG_DAILY_ASKS", 300), _int("H3RAG_SEARCHES_PER_MIN", 30))

    def admits(self, code):
        """True when no code is set or the given one matches it (compared in constant time)."""
        if not self.access_code:
            return True
        return code is not None and hmac.compare_digest(code.encode("utf-8"), self.access_code.encode("utf-8"))

    def take(self, kind, client):
        """Spend one call of `kind` ("ask" | "search") for the client: None when allowed, else "minute" or "day"."""
        with self.lock:
            now = self.clock()
            if self.today() != self.day:
                self.day, self.asked = self.today(), 0
            if kind == "ask" and self.asks_per_day and self.asked >= self.asks_per_day:
                return "day"
            if len(self.recent) >= MAX_CLIENTS:
                for key in [key for key, times in self.recent.items() if not times or now - times[-1] >= 60]:
                    del self.recent[key]
            times = self.recent[(kind, client)]
            while times and now - times[0] >= 60:
                times.popleft()
            if self.limits[kind] and len(times) >= self.limits[kind]:
                return "minute"
            times.append(now)
            if kind == "ask":
                self.asked += 1
            return None

    def refund(self):
        """Give back the day's count of an answer that cost nothing (it came from the cache); the minute keeps it."""
        with self.lock:
            self.asked = max(0, self.asked - 1)

    def asks_left(self):
        with self.lock:
            if self.today() != self.day:
                return self.asks_per_day or None
            return max(0, self.asks_per_day - self.asked) if self.asks_per_day else None
