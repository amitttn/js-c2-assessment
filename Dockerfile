# Secure Knowledge Assistant API image (FastAPI + LangGraph + MCP at /mcp).
# WHY: the FAISS/SQLite index in data/ is built on the host (`python -m scripts.ingest`)
# and copied in like the source files, so the container needs no ingest step to start.

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

# WHY: UID/GID 1000 matches the host user, so the bind-mounted ./logs stays writable.
# The app runs as a non-root user and its code is owned by root, so the process cannot modify it.
RUN groupadd --gid 1000 app \
    && useradd --uid 1000 --gid app --create-home app

COPY app/ ./app/
COPY scripts/ ./scripts/
COPY docs/ ./docs/
COPY data/ ./data/

RUN mkdir -p /app/logs && chown app:app /app/logs

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
