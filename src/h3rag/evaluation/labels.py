"""Golden-set labels -> relevant chunks.

A label is a quote from a document; a chunk is relevant to it when one of the
chunk's `sources` overlaps the place of the quote in that document. Matching
goes through positions, never through the chunk text, so the same labels work
for any chunking (rows rewritten as "Здоровье: 250", cards built from several
documents). Evidence items with the same `fact` are alternatives; a question
needs every one of its facts. Chunks with the other version's rule are found
the same way from `other_version_evidence`.
"""
import hashlib
import re
from collections import defaultdict


def quote_spans(text, quote):
    """Every (start, end) of `quote` in `text`, whitespace-insensitive."""
    words = quote.split()
    if not words:
        return []
    pattern = r"\s+".join(re.escape(w) for w in words)
    return [(m.start(), m.end()) for m in re.finditer(pattern, text)]


def facts(question, texts):
    """{fact: [(doc_id, start, end), ...]} for a golden question; texts: doc_id -> document text."""
    out = defaultdict(list)
    for ev in question.get("evidence") or []:
        for span in quote_spans(texts[ev["doc_id"]], ev["quote"]):
            out[ev.get("fact") or "-"].append((ev["doc_id"], *span))
    return dict(out)


class SourceIndex:
    """Which chunks cover which part of which document."""

    def __init__(self, chunks):
        self.by_doc = defaultdict(list)
        for chunk in chunks:
            for s in chunk["sources"]:
                self.by_doc[s["doc_id"]].append((s["start"], s["end"], chunk["chunk_id"]))

    def overlapping(self, doc_id, start, end):
        """Chunk ids whose sources overlap [start, end)."""
        return {cid for s, e, cid in self.by_doc.get(doc_id, ()) if s < end and e > start}

    def containing(self, doc_id, start, end):
        """Chunk ids with one source range holding all of [start, end)."""
        return {cid for s, e, cid in self.by_doc.get(doc_id, ()) if s <= start and end <= e}


def relevant_chunks(question, texts, index):
    """{fact: set of relevant chunk ids} for one golden question."""
    return {fact: set().union(*(index.overlapping(*span) for span in spans))
            for fact, spans in facts(question, texts).items()}


def other_version_chunks(question, texts, index, relevant):
    """Chunks with the other version's rule: they overlap other_version_evidence and are not relevant."""
    found = set()
    for ev in question.get("other_version_evidence") or []:
        for start, end in quote_spans(texts[ev["doc_id"]], ev["quote"]):
            found |= index.overlapping(ev["doc_id"], start, end)
    return found - relevant


def label_questions(questions, texts, chunks):
    """{question id: {"facts": {fact: chunk ids}, "other_version": chunk ids or None}} for a chunk set.

    "other_version" is None for questions without other-version evidence. Raises
    ValueError when a quote is not in its document or a fact has no chunk: the
    metrics would silently count such a fact as a miss.
    """
    index = SourceIndex(chunks)
    out, problems = {}, []
    for q in questions:
        missing = [f"{q['id']}: {kind} quote not found in {ev['doc_id']}: «{ev['quote'][:60]}»"
                   for kind in ("evidence", "other_version_evidence") for ev in q.get(kind) or []
                   if ev["doc_id"] not in texts or not quote_spans(texts[ev["doc_id"]], ev["quote"])]
        if missing:
            problems += missing
            continue
        fact_chunks = relevant_chunks(q, texts, index)
        problems += [f"{q['id']}: no chunk holds fact {fact!r}" for fact, ids in fact_chunks.items() if not ids]
        relevant = set().union(*fact_chunks.values())
        other = other_version_chunks(q, texts, index, relevant) if q.get("other_version_evidence") else None
        out[q["id"]] = {"facts": fact_chunks, "other_version": other}
    if problems:
        raise ValueError(f"{len(problems)} golden labels do not fit the corpus or the chunks:\n  "
                         + "\n  ".join(problems[:20]))
    return out


def texts_fingerprint(texts):
    """sha256 of the texts labels are found in (doc ids and texts): it changes when a text
    changes, not when document metadata does, so two runs on it share the same labels."""
    digest = hashlib.sha256()
    for doc_id in sorted(texts):
        for part in (doc_id, texts[doc_id]):
            digest.update(part.encode("utf-8"))
            digest.update(b"\0")
    return digest.hexdigest()
