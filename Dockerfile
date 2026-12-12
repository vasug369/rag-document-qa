FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so edits to the source don't invalidate this layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY web/ ./web/
COPY eval/ ./eval/
COPY migrations/ ./migrations/
COPY pyproject.toml README.md ./

# Documents and the index are mounted at runtime; the embedding model is
# downloaded into storage/models on first use and persists with that volume.
RUN mkdir -p /app/data /app/storage

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"

# One image, three entrypoints:
#   local single-user mode  uvicorn app.api:api            (default below)
#   multi-tenant API        uvicorn app.service.api:app
#   ingestion worker        python -m app.service.worker
CMD ["uvicorn", "app.api:api", "--host", "0.0.0.0", "--port", "8000"]
