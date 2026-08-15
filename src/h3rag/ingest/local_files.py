"""Verify the source files that were put on disk by hand (FizMiG PDF and xlsm).

Nothing is downloaded: the files come from the author's VK group. What matters
is that the pipeline runs on exactly the files the config describes, so a
silently replaced v2.95 is caught here instead of breaking evidence quotes in
the golden set much later.
"""
from pathlib import Path

from h3rag.hashing import file_sha256


class SourceMismatch(Exception):
    pass


def verify(source, files):
    """`files` is {key: {path, sha256, version}}; returns manifest entries."""
    entries = []
    for key, spec in files.items():
        if not isinstance(spec, dict) or "path" not in spec:
            continue
        path = Path(spec["path"])
        if not path.exists():
            raise SourceMismatch(f"{source}/{key}: file not found: {path}")
        actual = file_sha256(path)
        if actual.lower() != spec["sha256"].lower():
            raise SourceMismatch(
                f"{source}/{key}: sha256 mismatch for {path}\n  expected {spec['sha256'].lower()}\n  actual   {actual}"
            )
        entries.append({
            "source": source,
            "key": key,
            "path": path.as_posix(),
            "version": spec.get("version"),
            "sha256": actual,
            "bytes": path.stat().st_size,
        })
    return entries
