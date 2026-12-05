FROM python:3.13.3-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    REFERENCE_PATH=/app/tests/data/sample_games.csv

WORKDIR /app

COPY monitoring/requirements.txt /app/monitoring/requirements.txt
RUN pip install --no-cache-dir -r /app/monitoring/requirements.txt

# Drift code lives in the shared package; the sample CSV is the reference data
COPY src/steam_mlops /app/src/steam_mlops
COPY monitoring /app/monitoring
COPY tests/data/sample_games.csv /app/tests/data/sample_games.csv

RUN useradd --create-home --shell /usr/sbin/nologin appuser && chown -R appuser:appuser /app
USER appuser

CMD ["python", "-m", "monitoring.job"]
