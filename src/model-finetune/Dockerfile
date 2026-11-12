# Fine-tuning job: GPU PyTorch, open_clip, the glimpse-eval package and this trainer.
#
# The build context is src/, so the evaluation package can be copied in:
#   docker build -f src/model-finetune/Dockerfile -t <image> src
#
# The CUDA libraries come with the PyTorch wheels; the host only supplies the
# NVIDIA driver (Vertex AI does). The same image runs on CPU.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY model-finetune/pyproject.toml model-finetune/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# glimpse-eval supplies the metrics during training and the final evaluation.
# Its own dependencies (numpy, pillow, torch, open_clip, wandb) are locked above.
COPY glimpse-eval /opt/glimpse-eval
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python --no-deps /opt/glimpse-eval

# A plain Python base image does not ask for the GPU. These are the settings the
# nvidia/cuda images carry: they make the container runtime mount the host's
# driver and tell the loader where to find it. Without them PyTorch sees no GPU.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
RUN printf '/usr/local/nvidia/lib\n/usr/local/nvidia/lib64\n' > /etc/ld.so.conf.d/nvidia.conf

COPY model-finetune/ ./

ENTRYPOINT ["python", "-m", "app.train"]
