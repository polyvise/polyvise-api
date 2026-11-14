FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# uv.lock is optional until it is committed; with it, the build is pinned.
COPY pyproject.toml README.md uv.lock* ./
COPY src ./src
RUN if [ -f uv.lock ]; then uv sync --no-dev --locked; else uv sync --no-dev; fi

ENV POLYVISE_ENV=production
ENV PORT=8080

EXPOSE 8080
# One worker: background jobs and their checkpoints live in process memory.
CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn polyvise_api.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers"]
