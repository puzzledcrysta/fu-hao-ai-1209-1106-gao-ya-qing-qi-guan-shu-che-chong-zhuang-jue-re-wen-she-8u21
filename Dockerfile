FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    H2_TUBE_DB_PATH=/tmp/h2_tube_thermal.sqlite3

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY docs ./docs
COPY tests ./tests

EXPOSE 18485

CMD ["python3", "-m", "h2_tube_thermal.cli", "serve", "--host", "0.0.0.0", "--port", "18485"]
