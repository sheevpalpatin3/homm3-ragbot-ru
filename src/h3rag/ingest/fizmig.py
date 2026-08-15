import pymupdf
from pathlib import Path
from h3rag.hashing import file_sha256
from h3rag.jsonl import write_jsonl
from h3rag.config import load_config

CONFIG_PATH = "configs/ingest.yaml"


def check_hash(path, expected, algorithm="sha256"):
    digest = file_sha256(path, algorithm)
    if digest.lower() != expected.lower():
        raise ValueError(f"Ошибка проверки хэшей. expected: [{expected.lower()}] | current: [{digest.lower()}]")


def extract_pages(path, start, end, source, version):
    with pymupdf.open(path) as doc:
        pages = []
        for page_no in range(start, end+1):
            page = doc[page_no-1]
            record = {
                "doc_id": f"{source}:p{page_no}",
                "source": source,
                "source_version": version,
                "page": page_no,
                "text": page.get_text()
            }
            pages.append(record)
        return pages


def main():
    cfg = load_config(CONFIG_PATH)

    fizmig = cfg["fizmig"]["main"]
    fizmig_sample = fizmig["sample_pages"]
    fizmig_path = Path(fizmig["path"])
    out_path = Path(cfg["fizmig"]["out"])

    check_hash(path=fizmig_path, expected=fizmig["sha256"])

    pages = extract_pages(path=fizmig_path, start=fizmig_sample["start"], end=fizmig_sample["end"], source="fizmig", version=fizmig["version"])
    write_jsonl(out_path=out_path, records=pages)
    



if __name__ == "__main__":
    main()
