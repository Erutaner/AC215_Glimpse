# Search API for Cloud Run: CPU PyTorch, the SigLIP text encoder and an HNSW index.
# The model and index are not in the image; the service downloads the bundle
# named by INDEX_URI at start-up, so a new index is a redeploy without a rebuild.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# SigLIP's tokenizer is the one file the model needs from the Hugging Face Hub
# (a few MB). Fetch it at build time; at run time the service stays offline.
RUN python -c "import open_clip; open_clip.get_tokenizer('ViT-B-16-SigLIP')"
ENV HF_HUB_OFFLINE=1

COPY search_service ./search_service

ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn search_service.api:app --host 0.0.0.0 --port ${PORT} --log-level warning"]
