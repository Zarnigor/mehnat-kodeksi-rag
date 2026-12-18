# FastAPI backend. Dependency versions come from uv.lock; the bge-m3 model is not baked in:
# it is downloaded on first start into HF_HOME, which docker-compose mounts as a named volume.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
# The PyPI torch wheel for Linux pulls ~4.5 GB of CUDA/Triton that a CPU container cannot use.
# Install every other package at its locked version (--no-deps: the export already lists every
# transitive dependency, and resolving would pull CUDA torch back in), then the CPU build of
# the locked torch version.
RUN --mount=type=cache,target=/root/.cache/uv \
    TORCH_VERSION=$(uv export --frozen --no-dev --no-hashes --no-annotate --no-emit-project \
        | sed -n 's/^torch==\([^ ;]*\).*/\1/p') \
    && uv export --frozen --no-dev --no-hashes --no-annotate --no-emit-project \
        | grep -vE '^(torch|triton|nvidia-|cuda-)' > /tmp/requirements.txt \
    && uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-deps -r /tmp/requirements.txt \
    && uv pip install --python /app/.venv/bin/python --no-deps \
        --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}"

FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /home/app/.cache
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY app ./app
COPY scripts ./scripts
USER app
EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
