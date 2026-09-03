"""What a visitor of the page waits for: a fresh service, searches, an answer, a repeat, three at once.

    uv run python scripts/page_timing.py --name before

The script starts the API itself on a spare port (a cold start is one of the
numbers), with no access code, no limits and its journal in a temp folder,
then walks the page's path: POST /search, then POST /ask with the same body.
- how long until it takes visitors (/health), and until its examples are answered;
- ten searches in a row: the first one meets the service cold;
- one question as the page asks it: time to the sources, time to the answer;
- the same question again: what a repeat costs;
- three visitors at once, each with its own question.
Paid calls: the answer, its repeat (free once answers are cached) and the three
at once — about $0.035 at list price. The numbers go to eval/service/<name>.json.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx

SEARCHES = ["Сколько здоровья у Архангела?", "Как работает Мораль?", "What does the Armageddon spell do?",
            "Сколько стоит Чёрный дракон?", "Что даёт навык Логистика?", "Как работает удача в HotA?",
            "Какая скорость у Феникса?", "Что делает артефакт Сапоги-скороходы?",
            "Сколько урона наносит Молния?", "Какой прирост у Грифонов?"]
ASK = "Сколько золота стоит Архангел?"
AT_ONCE = ["Какая атака у Чёрного дракона?", "Что даёт навык Мудрость?", "Как работает заклинание Берсерк?"]
OUT = Path("eval/service")


def start(port, log):
    env = {k: v for k, v in os.environ.items() if not k.startswith("H3RAG_ACCESS")}
    env.update({"H3RAG_JOURNAL": tempfile.mkdtemp(prefix="h3rag_journal_"), "H3RAG_ASKS_PER_MIN": "0",
                "H3RAG_DAILY_ASKS": "0", "H3RAG_SEARCHES_PER_MIN": "0", "PYTHONIOENCODING": "utf-8"})
    return subprocess.Popen([sys.executable, "-m", "uvicorn", "h3rag.api.app:app", "--host", "127.0.0.1",
                             "--port", str(port)], env=env, stdout=log, stderr=subprocess.STDOUT)


def wait_ready(base, proc, timeout=600):
    """Seconds until /health answers (visitors may come) and until the examples are answered (if it does that)."""
    started, up = time.perf_counter(), None
    while time.perf_counter() - started < timeout:
        if proc.poll() is not None:
            raise SystemExit("the API exited, see the log")
        try:
            health = httpx.get(f"{base}/health", timeout=5).json()
            up = up or round(time.perf_counter() - started, 1)
            if health.get("prewarm", {}).get("state", "done") in ("done", "off", "failed"):
                return up, round(time.perf_counter() - started, 1), health
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise SystemExit("the API did not come up")


def timed(client, path, body):
    started = time.perf_counter()
    resp = client.post(path, json=body, timeout=180)
    return round((time.perf_counter() - started) * 1000), resp


def visit(base, question):
    """The page's path for one question: /search, then /ask with the same body."""
    with httpx.Client(base_url=base) as client:
        body = {"question": question, "version": None}
        search_ms, found = timed(client, "/search", body)
        ask_ms, answered = timed(client, "/ask", body)
    data = answered.json() if answered.status_code == 200 else {}
    return {"question": question, "status": answered.status_code, "to_sources_ms": search_ms,
            "to_answer_ms": search_ms + ask_ms, "ask_ms": ask_ms,
            "search_retrieve_ms": found.json().get("retrieve_ms") if found.status_code == 200 else None,
            "ask_retrieve_ms": data.get("retrieve_ms"), "generate_ms": data.get("generate_ms"),
            "cached": data.get("cached"), "refusal": data.get("refusal")}


def main():
    parser = argparse.ArgumentParser(description="Time the page's path through a freshly started API")
    parser.add_argument("--name", required=True, help="eval/service/<name>.json")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = Path(tempfile.gettempdir()) / f"h3rag_page_timing_{args.name}.log"
    with open(log_path, "w", encoding="utf-8") as log:
        proc = start(args.port, log)
        try:
            up_s, ready_s, health = wait_ready(base, proc)
            print(f"up in {up_s} s, examples ready in {ready_s} s; log: {log_path}")
            searches = []
            with httpx.Client(base_url=base) as client:
                for q in SEARCHES:
                    ms, resp = timed(client, "/search", {"question": q})
                    searches.append({"question": q, "ms": ms, "retrieve_ms": resp.json()["retrieve_ms"]})
                    print(f"search {ms:>6} ms  {q}")
            first = visit(base, ASK)
            print("visit:", first)
            repeat = visit(base, ASK)
            print("repeat:", repeat)
            started = time.perf_counter()
            with ThreadPoolExecutor(len(AT_ONCE)) as pool:
                together = list(pool.map(lambda q: visit(base, q), AT_ONCE))
            together_s = round(time.perf_counter() - started, 1)
            for v in together:
                print("at once:", v)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    run = {"name": args.name, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "up_s": up_s, "ready_s": ready_s, "health": health, "searches": searches, "visit": first, "repeat": repeat,
           "at_once": together, "at_once_wall_s": together_s}
    path = OUT / f"{args.name}.json"
    path.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
    warm = sorted(s["ms"] for s in searches[1:])
    print(f"\nup {up_s} s, examples ready {ready_s} s | first search {searches[0]['ms']} ms, "
          f"the next nine p50 {warm[len(warm) // 2]} ms")
    print(f"visit: sources {first['to_sources_ms']} ms, answer {first['to_answer_ms']} ms "
          f"(/ask beyond the model's call: {first['ask_ms'] - first['generate_ms']} ms)")
    print(f"repeat: answer {repeat['to_answer_ms']} ms; three at once: {[v['to_answer_ms'] for v in together]} ms, "
          f"wall {together_s} s -> {path}")


if __name__ == "__main__":
    main()
