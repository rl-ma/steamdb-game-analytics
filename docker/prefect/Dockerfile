# Prefect server and the training worker share this image (see docker-compose.yml).
FROM python:3.13.3-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data

WORKDIR /app

COPY requirements.txt pyproject.toml /app/
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
RUN pip install --no-cache-dir --no-deps /app

CMD ["python", "-m", "steam_mlops.flow"]
