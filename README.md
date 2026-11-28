# DVC and MLflow: FastAPI model serving

Digits classifier (RandomForest) trained with MLflow, tracked on Dagshub, and served by a
FastAPI app (`POST /predict`). A GitHub Actions workflow builds a Docker image; during the
build the **latest registered model is fetched from Dagshub through MLflow**.

| File | Purpose |
|---|---|
| `train.py` | Trains 2 models, logs them to Dagshub, registers the best as `digits-random-forest` |
| `fetch_model.py` | Run at `docker build`: downloads the latest registered model version |
| `app.py` | FastAPI app with a single endpoint `POST /predict` |
| `Dockerfile` | Builds the image (credentials passed as BuildKit secrets) |
| `.github/workflows/docker-build.yml` | CI: build, smoke-test `/predict`, push to GHCR |

## Run

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/<owner>/<repo>.mlflow
export MLFLOW_TRACKING_USERNAME=<dagshub username>
export MLFLOW_TRACKING_PASSWORD=<dagshub access token>
pip install -r requirements.txt
python train.py            # log runs + register the best model
```

GitHub repo secrets required: `MLFLOW_TRACKING_URI`, `DAGSHUB_USER`, `DAGSHUB_TOKEN`.

```bash
docker build -t digits-api \
  --secret id=mlflow_tracking_uri,env=MLFLOW_TRACKING_URI \
  --secret id=dagshub_user,env=MLFLOW_TRACKING_USERNAME \
  --secret id=dagshub_token,env=MLFLOW_TRACKING_PASSWORD .
docker run -p 8000:8000 digits-api
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"features": [[0,0,5,13,9,1,0,0,0,0,13,15,10,15,5,0,0,3,15,2,0,11,8,0,0,4,12,0,0,8,8,0,0,5,8,0,0,9,8,0,0,4,11,0,1,12,7,0,0,2,14,5,10,12,0,0,0,0,6,13,10,0,0,0]]}'
```
