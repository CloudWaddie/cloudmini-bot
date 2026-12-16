# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin botuser

COPY pyproject.toml ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && chown -R botuser:botuser /app

USER botuser

STOPSIGNAL SIGTERM

# Pure outbound Discord Gateway worker — intentionally no EXPOSE or listening ports.
CMD ["python", "-m", "cloudmini_bot"]
