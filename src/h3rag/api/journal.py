"""What the demo was asked and how the answers were rated: a JSON line per event, no addresses.

    data/journal/asks.jsonl       question, version, refusal, citations, sources, cached, timings, the
                                  entities found and the names the rewrite added
    data/journal/feedback.jsonl   the ask it rates, up or down, an optional comment

H3RAG_JOURNAL (a folder) moves it; an empty value turns it off. The page says
that questions and ratings are kept. `make journal` prints a summary:

    uv run python -m h3rag.api.journal [--folder data/journal] [--comments 5]
"""
import argparse
import json
import os
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from h3rag.evaluation.metrics import percentile  # the evaluation's: p95 of the service and of the runs alike


class Journal:
    def __init__(self, folder):
        self.folder = Path(folder) if folder else None
        self.lock = threading.Lock()

    @classmethod
    def from_env(cls):
        return cls(os.environ.get("H3RAG_JOURNAL", "data/journal"))

    def write(self, kind, record):
        if not self.folder:
            return
        line = json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record},
                          ensure_ascii=False)
        with self.lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            with open(self.folder / f"{kind}.jsonl", "a", encoding="utf-8") as f:
                f.write(line + "\n")


def read(folder, kind):
    path = Path(folder) / f"{kind}.jsonl"
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summary(folder, now=None, comments=5):
    """The journal in numbers: asks, waits, refusals, ratings, the most asked questions, the last comments."""
    now = now or datetime.now(timezone.utc)
    asks, rated = read(folder, "asks"), read(folder, "feedback")
    fresh = [a for a in asks if not a.get("cached")]
    waits = [a.get("answer_ms", a.get("generate_ms")) for a in fresh]
    ratings = Counter(r["rating"] for r in rated)
    return {
        "asks": len(asks),
        "last_day": sum(1 for a in asks if now - datetime.fromisoformat(a["at"]) < timedelta(days=1)),
        "questions": len({a["question"].strip().lower() for a in asks}),
        "refusals": sum(1 for a in asks if a.get("refusal")),
        "cached": len(asks) - len(fresh),
        "answer_ms": {"p50": percentile([w for w in waits if w is not None], 50),
                      "p95": percentile([w for w in waits if w is not None], 95)},
        "retrieve_ms": {"p50": percentile([a["retrieve_ms"] for a in asks], 50),
                        "p95": percentile([a["retrieve_ms"] for a in asks], 95)},
        "ratings": {"up": ratings.get("up", 0), "down": ratings.get("down", 0)},
        "top": Counter(a["question"].strip() for a in asks).most_common(5),
        # no entity found: what the slang list may lack; asks before it have no "understood"
        "no_entity": [a["question"] for a in asks if (a.get("understood") or {}).get("entities") == []][-10:],
        "comments": [{"at": r["at"], "rating": r["rating"], "comment": r["comment"]}
                     for r in rated if r.get("comment")][-comments:],
        "first": asks[0]["at"] if asks else None, "last": asks[-1]["at"] if asks else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Summary of the demo's journal")
    parser.add_argument("--folder", default=os.environ.get("H3RAG_JOURNAL", "data/journal"))
    parser.add_argument("--comments", type=int, default=5)
    args = parser.parse_args()
    s = summary(args.folder, comments=args.comments)
    if not s["asks"]:
        print(f"{args.folder}: no asks yet")
        return
    print(f"{args.folder}: {s['first']} … {s['last']}")
    print(f"asks {s['asks']} (last 24 h: {s['last_day']}), distinct questions {s['questions']}, "
          f"refusals {s['refusals']}, from the cache {s['cached']}")
    print(f"wait for a new answer p50 {s['answer_ms']['p50']} ms, p95 {s['answer_ms']['p95']} ms; "
          f"search p50 {s['retrieve_ms']['p50']} ms, p95 {s['retrieve_ms']['p95']} ms")
    print(f"ratings: up {s['ratings']['up']}, down {s['ratings']['down']}")
    print("most asked:")
    for question, n in s["top"]:
        print(f"  {n:>3}  {question}")
    if s["no_entity"]:
        print("no entity found (the slang list may lack a name):")
        for question in s["no_entity"]:
            print(f"  {question}")
    if s["comments"]:
        print("last comments:")
        for c in s["comments"]:
            print(f"  {c['at']} {c['rating']:>4}  {c['comment']}")


if __name__ == "__main__":
    main()
