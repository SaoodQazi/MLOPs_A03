# ---------- Stage 1: lean non-root FastAPI backend ----------
# Build:  docker build --target api -t propval-api:1.0 .
FROM python:3.11.11-slim AS api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
RUN useradd --create-home --uid 1001 appuser
COPY app ./app
COPY artifacts ./artifacts
RUN mkdir -p artifacts && chown -R appuser:appuser /srv
USER appuser
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host ${API_HOST:-0.0.0.0} --port ${API_PORT:-8000}"]

# ---------- Final stage: Astro Runtime (used by `astro dev start`) ----------
# IMPORTANT: replace this tag with the exact FROM line `astro dev init` generated for you.
FROM astrocrpublic.azurecr.io/runtime:3.0-6
