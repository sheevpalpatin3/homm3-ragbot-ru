import os

import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
        return cfg


def qdrant_url(index_cfg):
    """The Qdrant to talk to: H3RAG_QDRANT_URL (a container, a second instance) over configs/index.yaml."""
    return os.environ.get("H3RAG_QDRANT_URL") or index_cfg["qdrant_url"]


def on_device(model_cfg):
    """A local model's config with H3RAG_DEVICE (cuda | cpu) over its device; on the CPU in float32."""
    device = os.environ.get("H3RAG_DEVICE")
    if not device:
        return model_cfg
    return {**model_cfg, "device": device, **({"dtype": "float32"} if device == "cpu" else {})}
