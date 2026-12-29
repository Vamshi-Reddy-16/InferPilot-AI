FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    INFERPILOT_TELEMETRY_BACKEND=postgres \
    INFERPILOT_TELEMETRY_POSTGRES_DSN=postgresql://inferpilot:inferpilot@postgres:5432/inferpilot \
    INFERPILOT_CACHE_BACKEND=redis \
    INFERPILOT_CACHE_REDIS_URL=redis://redis:6379/0

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[postgres,cache,observability]"

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 CMD python -c \
  "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "inferpilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
