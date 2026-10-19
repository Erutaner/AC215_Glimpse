# CLIP embedding service. CUDA is used automatically when the container is
# started with a GPU (see docker-compose.gpu.yml); otherwise it runs on CPU.
FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (cached layer), project code after.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Pretrained weights are baked into the image so the service starts without
# network access: CLIP ViT-B/32 (OpenAI weights, QuickGELU variant) and the
# LAION aesthetic head. HF_HOME lives inside the image on purpose: a mounted
# cache volume must not shadow it.
ARG CLIP_MODEL=ViT-B-32-quickgelu
ARG CLIP_PRETRAINED=openai
ENV HF_HOME=/app/hf-cache
RUN mkdir -p /app/weights \
    && curl -fsSL -o /app/weights/sa_0_4_vit_b_32_linear.pth \
       https://github.com/LAION-AI/aesthetic-predictor/raw/main/sa_0_4_vit_b_32_linear.pth \
    && python -c "import open_clip; open_clip.create_model_and_transforms('${CLIP_MODEL}', pretrained='${CLIP_PRETRAINED}')"

COPY . .

EXPOSE 8100
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8100", "--log-level", "info"]
