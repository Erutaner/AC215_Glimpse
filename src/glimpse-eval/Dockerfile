# Glimpse evaluation container.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv sync --extra models --extra tracking --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    GLIMPSE_EVAL_CACHE=/cache/embeddings
VOLUME ["/data", "/cache", "/results"]

ENTRYPOINT ["glimpse-eval"]
CMD ["--help"]
