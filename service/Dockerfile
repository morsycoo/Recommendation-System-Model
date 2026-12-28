FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RECOMMENDER_DATA_DIR=/app/archive \
    RECOMMENDER_ARTIFACT_PATH=/app/service/artifacts/model.joblib \
    RECOMMENDER_DATABASE_PATH=/app/service/data/events.sqlite3

WORKDIR /app
COPY service/requirements.txt /app/service/requirements.txt
RUN pip install --no-cache-dir -r /app/service/requirements.txt
COPY service /app/service
COPY archive /app/archive
WORKDIR /app/service
EXPOSE 5000
CMD ["python", "recommender_system_service.py"]
