"""Download the local models once (make models): the embedder and the configured reranker.

Everything after this runs offline (HF_HUB_OFFLINE=1 in make eval, make api). The
reranker comes at the revision pinned in configs/models.yaml; the embedder at the
latest one, as make index has always used it.
"""
import sys

from huggingface_hub import snapshot_download

from h3rag.config import load_config

sys.stdout.reconfigure(encoding="utf-8")
models = load_config("configs/models.yaml")
reranker = load_config("configs/retrieval.yaml").get("reranker") or "none"
wanted = [(models["embedder"]["name"], None)]
if reranker != "none":
    spec = models["rerankers"][reranker]
    wanted.append((spec["name"], spec.get("revision")))
for name, revision in wanted:
    path = snapshot_download(name, revision=revision, ignore_patterns=["assets/*", "*.png", "onnx/*"])
    print(f"{name}{'@' + revision[:12] if revision else ''} -> {path}")
