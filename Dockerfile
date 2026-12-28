# OPTIONAL Docker image — the supported production path is native Linux
# (scripts/install_linux.sh). This image runs only the backend+frontend;
# MariaDB/PostgreSQL/Redis/Qdrant are external (see docker-compose.yml).
FROM python:3.12-slim AS frontend
WORKDIR /build
# Frontend build is done on the host/CI (npm ci && npm run build) and copied
# in below, so this image stays small and does not need Node at runtime.
FROM python:3.12-slim
WORKDIR /app
COPY backend/requirements.lock.txt backend/requirements.lock.txt
RUN pip install --no-cache-dir -r backend/requirements.lock.txt
COPY backend backend
COPY docs/schema_catalog.json docs/schema_catalog.json
COPY frontend/dist frontend/dist
COPY .env.example .env.example
EXPOSE 8000
# Provide real configuration via environment variables / a mounted .env.
CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
