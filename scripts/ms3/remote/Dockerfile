FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /uvx /bin/
ENV UV_LINK_MODE=copy UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_INSTALLS=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
WORKDIR /app
RUN uv venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
# Explicit CUDA source bypasses glimpse-eval's Linux uv CPU-wheel source rule.
RUN uv pip install --python /opt/venv/bin/python torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
COPY scripts/ms3/remote/requirements-linux.lock.txt /app/requirements-linux.lock.txt
RUN uv pip install --python /opt/venv/bin/python -r /app/requirements-linux.lock.txt
COPY src/glimpse-eval /app/src/glimpse-eval
RUN uv pip install --python /opt/venv/bin/python --no-deps -e /app/src/glimpse-eval \
    && uv pip check --python /opt/venv/bin/python \
    && python -c "import torch; assert torch.version.cuda == '12.4'" \
    && uv pip freeze --python /opt/venv/bin/python > /opt/eval-installed.txt
COPY scripts/ms3/remote /app/remote
VOLUME ["/data", "/cache", "/results"]
ENTRYPOINT ["python", "/app/remote/remote_eval.py"]
CMD ["plan"]

