FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends alsa-utils \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    ASR_WS_URL=ws://127.0.0.1:8621/asr/stream \
    TRANSLATOR_URL=http://127.0.0.1:9001 \
    TRANSLATE_TIMEOUT_S=3 \
    TAIL_DEBOUNCE_MS=250 \
    PORT=8630

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY interpret_gateway ./interpret_gateway
COPY gateway.py ./
COPY tools ./tools
RUN uv sync --frozen --no-dev

EXPOSE 8630

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8630\")}/health', timeout=3).read()" || exit 1

CMD ["python", "gateway.py"]
