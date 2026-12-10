FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.15 /uv /uvx /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_LINK_MODE=copy \
    PYTHONPATH=/app/ui/src:/app/v2/src

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --frozen --no-dev --group ui

COPY configs ./configs
COPY ui/src ./ui/src
COPY v2/src ./v2/src
COPY v2/configs ./v2/configs

EXPOSE 8765

CMD ["uv", "run", "--no-sync", "python", "-m", "landcover_ui", "--host", "0.0.0.0", "--port", "8765"]
