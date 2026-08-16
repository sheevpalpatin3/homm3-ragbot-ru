"""Fixed-size chunking: windows of `size` characters with `overlap`, blind to structure.

The baseline. Kept as the reference row of the chunking comparison.
"""
from h3rag.chunk.records import make_record, pure_versions


def chunk_page(doc, start):
    """Page of the block the chunk starts in (page records carry it directly)."""
    for span in doc.get("spans", []):
        if span["start"] <= start < span["end"] + 2:
            return span["page"]
    return doc.get("page")


def chunk_versions(doc, start, end):
    """A chunk made only of blocks marked with one version gets that version.

    Anything else (unmarked text, or a mix) gets the document's versions: a chunk
    with an [SoD] box and common text around it still describes both versions.
    """
    marks = [s["versions"] for s in doc.get("spans", []) if s["start"] < end and s["end"] > start]
    return pure_versions(marks, doc.get("versions", []))


def chunk_document(doc, size, overlap):
    text = doc["text"]
    records = []
    for no, char_start in enumerate(range(0, len(text), size - overlap)):
        char_end = min(char_start + size, len(text))
        record = make_record(doc, f"{doc['doc_id']}#c{no}", "fixed", text[char_start:char_end],
                             [(doc["doc_id"], char_start, char_end)], chunk_page(doc, char_start),
                             chunk_versions(doc, char_start, char_end))
        record["char_start"], record["char_end"] = char_start, char_end
        records.append(record)
        if char_end == len(text):
            break
    return records
