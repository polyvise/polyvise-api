FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv sync --no-dev
ENV POLYVISE_ENV=production PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "uv run --no-dev uvicorn polyvise_api.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
