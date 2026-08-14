import json
import hashlib

def file_sha256(path):
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        return digest


def text_sha256(path):
    """sha256 of a text file with its line ends as LF: a Windows checkout (CRLF) hashes like the repository.

    For a file with LF line ends it equals file_sha256, so hashes recorded before stay valid.
    """
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def config_hash(obj):
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    short = hashlib.sha256(payload).hexdigest()[:12]
    return short
