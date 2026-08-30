"""Evaluation runs: search every golden question and keep what is needed to score it.

A run stores, for every (question, query language): the rank of the first
relevant chunk of each fact, the rank of the first other-version chunk, the
search latency and the top chunk ids with scores. Metrics are computed from the
ranks (metrics.py), so they can be recomputed for another k, split or grouping
without searching again.

    eval/runs/NNN_<name>.json   named runs; committed, the experiment table is built from them
    <last>                      the latest run, named or not (configs/eval.yaml: last)

Nothing here knows what is being searched: `search` is any function from a query
to [(chunk_id, score), ...], best first.
"""
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from h3rag.evaluation.golden import query_variants
from h3rag.evaluation.metrics import first_rank

RUN_FORMAT = 1
NAME_RE = re.compile(r"^[\w.-]+$")


def assign_splits(questions, dev_share):
    """{question id: "dev" | "test"}: about dev_share of every category goes to dev.

    Questions of the `version` category about the same entities form one group:
    the two questions of a version pair differ only in the version asked, so
    tuning on one would leak into the other. Other questions are groups of one.
    Within a category, groups are ordered by a hash of their key and go to dev
    while they fit into round(dev_share * size). The result does not depend on
    the file order; a new question moves at most a group or two of its category.
    """
    groups = {}
    for q in questions:
        paired = q["category"] == "version" and q.get("entities")
        key = "version:" + ",".join(sorted(q["entities"])) if paired else q["id"]
        groups.setdefault(q["category"], {}).setdefault(key, []).append(q["id"])
    splits = {}
    for by_key in groups.values():
        target = round(dev_share * sum(len(ids) for ids in by_key.values()))
        taken = 0
        for key in sorted(by_key, key=lambda k: hashlib.sha256(k.encode("utf-8")).hexdigest()):
            ids = by_key[key]
            side = "dev" if taken + len(ids) <= target else "test"
            taken += len(ids) if side == "dev" else 0
            splits.update((qid, side) for qid in ids)
    return splits


def evaluate(questions, labels, search, queries, depth, keep, splits, steps=None, notes=None):
    """Search every question in every query language; one result dict per (question, language).

    queries: {language: question field}, e.g. {"ru": "question", "en": "question_en"}; a question
    without the field (a variant only some questions have) is not asked in that language, and a
    field with several formulations asks each (ids "q003~2", ...: golden.query_variants);
    splits: {question id: "dev" | "test"} (assign_splits over the whole set, not a subset);
    steps (optional): a function giving the time of each step of the last search,
    {step: ms}, kept as stages_ms (what a reranker adds is then measured per query);
    notes (optional): a function giving a dict about the last search (the version
    it was served with, say), kept as notes when not empty.
    The first search is a warm-up and is not timed (model and connection set-up).
    """
    if questions:
        search(questions[0][next(iter(queries.values()))])
    results = []
    for lang, field in queries.items():
        for q in questions:
            if field not in q:
                continue
            for qid, text in query_variants(q, field):
                start = time.perf_counter()
                hits = search(text)
                elapsed = (time.perf_counter() - start) * 1000
                ranking = [chunk_id for chunk_id, _ in hits[:depth]]
                label = labels[q["id"]]
                result = {
                    "qid": qid,
                    "lang": lang,
                    "category": q["category"],
                    "split": splits[q["id"]],
                    "version": q.get("version"),
                    "query": text,
                    "fact_ranks": {fact: first_rank(ranking, ids) for fact, ids in label["facts"].items()},
                    "latency_ms": round(elapsed, 1),
                    "top": [[chunk_id, round(score, 4)] for chunk_id, score in hits[:keep]],
                }
                if label["other_version"] is not None:
                    result["other_version_rank"] = first_rank(ranking, label["other_version"])
                timed = steps() if steps else None
                if timed:
                    result["stages_ms"] = {step: round(ms, 1) for step, ms in timed.items()}
                noted = notes() if notes else None
                if noted:
                    result["notes"] = noted
                results.append(result)
    return results


def dump_run(run):
    """Setup and summary pretty-printed, one line per result: readable, and a diff shows which questions moved."""
    head = json.dumps({k: v for k, v in run.items() if k != "results"}, ensure_ascii=False, indent=1)
    rows = ",\n".join(json.dumps(r, ensure_ascii=False) for r in run["results"])
    return head[:-2] + ',\n "results": [\n' + rows + "\n ]\n}\n"


def save_run(run, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(dump_run(run), encoding="utf-8")
    tmp.replace(path)


def load_run(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def numbered_runs(runs_dir):
    """Named runs in order: [(Path, number), ...]."""
    found = []
    for path in Path(runs_dir).glob("*.json"):
        m = re.match(r"^(\d{3})_", path.name)
        if m:
            found.append((path, int(m.group(1))))
    return sorted(found, key=lambda x: x[1])


def named_path(runs_dir, name, force=False):
    """eval/runs/NNN_<name>.json: the next number, or the existing file of that name with force."""
    if not NAME_RE.match(name):
        raise SystemExit(f"run name {name!r}: use letters, digits, '_', '.', '-'")
    runs = numbered_runs(runs_dir)
    for path, _ in runs:
        if path.stem[4:] == name:
            if not force:
                raise SystemExit(f"{path} exists: pick another name, or ARGS=--force to overwrite it")
            return path
    number = runs[-1][1] + 1 if runs else 0
    return Path(runs_dir) / f"{number:03d}_{name}.json"


def resolve(ref, runs_dir, last):
    """A run file from "last", a number ("0", "003"), a name ("baseline") or a path."""
    if ref == "last":
        path = Path(last)
    elif Path(ref).is_file():
        path = Path(ref)
    else:
        runs = numbered_runs(runs_dir)
        matches = [p for p, n in runs if (ref.isdigit() and n == int(ref)) or p.stem[4:] == ref]
        if len(matches) != 1:
            known = ", ".join(p.stem for p, _ in runs) or "none"
            raise SystemExit(f"no single run matches {ref!r}; named runs: {known}")
        path = matches[0]
    if not path.is_file():
        raise SystemExit(f"{path} not found: run make eval first")
    return path


def git_state():
    """The commit the code was at, and whether it had uncommitted changes (untracked files aside)."""
    try:
        def git(*args):
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": git("rev-parse", "--short=12", "HEAD"),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return None
