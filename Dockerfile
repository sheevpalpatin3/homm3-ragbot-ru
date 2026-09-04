# The API image (make api in a container).
#
# The image holds the code and its locked dependencies, nothing else: the data (data/: the corpus,
# the chunks, the entity registry), the Hugging Face models (embedder, reranker) and the key of the
# language model stay outside and are mounted or passed by docker compose (service `api`).
# torch comes from the CUDA 12.8 index as in uv.lock: the same image runs on a GPU (compose
# profile `gpu`) and, slower, on the CPU (H3RAG_DEVICE=cpu, H3RAG_RERANKER=none).
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1

# dependencies first: a code change does not reinstall torch. The uv cache is a build cache
# mount, not a layer: baked in, it doubled the image (7.2 GB of cache next to a 7.5 GB venv).
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY configs ./configs
COPY eval/golden ./eval/golden
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "h3rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
