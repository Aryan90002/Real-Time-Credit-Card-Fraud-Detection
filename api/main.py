from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference import load_model_bundle, score_transaction

app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.0.0",
    description="Scores transactions using a locally trained stacked fraud detection model.",
)


class PredictionRequest(BaseModel):
    features: dict[str, float | int | str | None] = Field(
        ..., description="Feature names and values matching the training dataset"
    )


class BatchPredictionRequest(BaseModel):
    transactions: list[PredictionRequest] = Field(..., min_length=1, max_length=500)


@app.get("/health")
def health():
    try:
        bundle = load_model_bundle()
        return {"status": "ready", "feature_count": len(bundle["features"])}
    except (FileNotFoundError, ValueError):
        return {"status": "model_not_trained", "message": "Train the model before scoring."}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        return score_transaction(request.features)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):
    try:
        return {
            "count": len(request.transactions),
            "results": [score_transaction(item.features) for item in request.transactions],
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
