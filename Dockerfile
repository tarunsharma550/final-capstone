FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# Install the package (dependencies come from pyproject.toml). Add ".[azure]" for Azure Blob support.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[azure]"

# Synthetic documents; the app builds its graph from these if no saved graph exists.
COPY data ./data

RUN useradd --create-home app && chown -R app /app
USER app

ENV HEALTHRAG_DATA_DIR=/app/data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

# One worker on purpose: the in-memory cache, SRE state and telemetry are per process.
CMD ["uvicorn", "healthrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
