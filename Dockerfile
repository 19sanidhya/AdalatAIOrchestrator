FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY alembic.ini .
COPY migrations migrations
COPY adalat adalat
COPY mock_ml mock_ml
RUN mkdir /pdfs && chown 10001 /pdfs
FROM base AS test
RUN uv sync --frozen
COPY tests tests
USER 10001
CMD ["python","-m","pytest","-p","no:cacheprovider","-q"]
FROM base AS runtime
USER 10001
CMD ["uvicorn","adalat.api:app","--host","0.0.0.0"]
