FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN groupadd --system app \
    && useradd --system --gid app --create-home app

COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=app:app . /app
RUN mkdir -p /app/data/rag/cache /app/data/memory \
    && chown -R app:app /app/data/rag/cache /app/data/memory

USER app

EXPOSE 8080

CMD ["python", "-m", "app"]
