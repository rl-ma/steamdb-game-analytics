FROM python:3.13.3-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_PATH=/app/tests/data/sample_games.csv

WORKDIR /app

COPY simulator/requirements.txt /app/simulator/requirements.txt
RUN pip install --no-cache-dir -r /app/simulator/requirements.txt

COPY simulator /app/simulator
COPY tests/data/sample_games.csv /app/tests/data/sample_games.csv

RUN useradd --create-home --shell /usr/sbin/nologin appuser && chown -R appuser:appuser /app
USER appuser

ENTRYPOINT ["python", "-m", "simulator"]
