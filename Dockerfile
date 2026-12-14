# TA grading assistant: one container that runs the web app.
# The SQLite files are not in the image: they live in /data, a directory on the host (compose.yaml).
# API keys are not in the image either: compose passes them from .env at run time.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Dependencies come from uv.lock, the same versions as in development.
RUN pip install --no-cache-dir uv==0.13.8
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY grader ./grader
COPY data ./data

# Runs as an unprivileged user. Inside the container the server listens on all interfaces so that
# Docker can forward the port; compose.yaml publishes it on the host's 127.0.0.1 only.
RUN useradd --create-home --uid 1000 grader && mkdir -p /data && chown grader /data
USER grader
ENV PATH=/opt/venv/bin:$PATH \
    GRADER_DATA_DIR=/data \
    GRADER_HOST=0.0.0.0 \
    GRADER_PORT=8000
EXPOSE 8000
CMD ["python", "-m", "grader.web"]
