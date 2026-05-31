# Application image for the GenAI platform API (serves the built UI too).
FROM python:3.12-slim

WORKDIR /app

# System deps kept minimal; psycopg[binary] and redis are pure-wheel installs.
COPY pyproject.toml ./
COPY genai_platform ./genai_platform
COPY api ./api

RUN pip install --no-cache-dir -e ".[api,infra]"

# Copy the prebuilt UI if present (built with: cd web && npm run build).
COPY web/dist ./web/dist

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
