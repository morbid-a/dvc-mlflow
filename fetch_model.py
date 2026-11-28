"""Download the latest registered model version from the MLflow registry (Dagshub).

Runs during `docker build`. Reads MLFLOW_TRACKING_URI / MLFLOW_TRACKING_USERNAME /
MLFLOW_TRACKING_PASSWORD from the environment.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

MODEL_NAME = os.environ.get("MODEL_NAME", "digits-random-forest")
OUT_DIR = Path(os.environ.get("MODEL_DIR", "model"))

client = MlflowClient()
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
if not versions:
    sys.exit(f"No registered versions found for model '{MODEL_NAME}'. Run train.py first.")

latest = max(versions, key=lambda v: int(v.version))
uri = f"models:/{MODEL_NAME}/{latest.version}"
print(f"Fetching latest model: {uri}")

with tempfile.TemporaryDirectory() as tmp:
    mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=tmp)
    # locate the folder that holds the MLmodel file
    mlmodel = next(Path(tmp).rglob("MLmodel"))
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    shutil.copytree(mlmodel.parent, OUT_DIR)

print(f"Model saved to {OUT_DIR.resolve()}")
