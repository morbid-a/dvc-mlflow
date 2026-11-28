import os
from contextlib import asynccontextmanager

import mlflow.sklearn
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

MODEL_DIR = os.environ.get("MODEL_DIR", "model")
N_FEATURES = 64  # 8x8 digit images, flattened
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = mlflow.sklearn.load_model(MODEL_DIR)
    yield
    state.clear()


app = FastAPI(title="Digits classifier", lifespan=lifespan)


class PredictRequest(BaseModel):
    features: list[list[float]] = Field(
        ..., description=f"One or more rows of {N_FEATURES} pixel values (0-16)."
    )

    @field_validator("features")
    @classmethod
    def check_shape(cls, rows):
        if not rows:
            raise ValueError("features must not be empty")
        for row in rows:
            if len(row) != N_FEATURES:
                raise ValueError(f"each row must contain exactly {N_FEATURES} values")
        return rows


class PredictResponse(BaseModel):
    predictions: list[int]


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    preds = state["model"].predict(req.features)
    return PredictResponse(predictions=[int(p) for p in preds])
