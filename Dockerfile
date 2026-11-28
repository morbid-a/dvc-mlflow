# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY fetch_model.py app.py ./

# Fetch the latest trained model from Dagshub (through MLflow) at build time.
# Credentials come in as BuildKit secrets, so they are never stored in an image layer.
RUN --mount=type=secret,id=mlflow_tracking_uri \
    --mount=type=secret,id=dagshub_user \
    --mount=type=secret,id=dagshub_token \
    MLFLOW_TRACKING_URI="$(cat /run/secrets/mlflow_tracking_uri)" \
    MLFLOW_TRACKING_USERNAME="$(cat /run/secrets/dagshub_user)" \
    MLFLOW_TRACKING_PASSWORD="$(cat /run/secrets/dagshub_token)" \
    python fetch_model.py

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
