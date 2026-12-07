from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference import load_model_bundle, score_transaction, score_transactions
from src.online_features import SQLiteTransactionHistory

app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.1.0",
    description="Scores transactions using a locally trained stacked fraud detection model.",
)
transaction_history = SQLiteTransactionHistory()


class PredictionRequest(BaseModel):
    features: dict[str, float | int | str | None] = Field(
        ..., description="Pre-engineered feature names and values matching the training dataset"
    )


class BatchPredictionRequest(BaseModel):
    transactions: list[PredictionRequest] = Field(..., min_length=1, max_length=500)


class RawTransactionRequest(BaseModel):
    card_token: str = Field(..., min_length=1, max_length=256)
    timestamp: datetime
    amount: float = Field(..., ge=0)
    merchant: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    state: str = Field(..., min_length=1)
    cardholder_lat: float = Field(..., ge=-90, le=90)
    cardholder_long: float = Field(..., ge=-180, le=180)
    merchant_lat: float = Field(..., ge=-90, le=90)
    merchant_long: float = Field(..., ge=-180, le=180)
    city_population: int = Field(..., ge=0)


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
            "results": score_transactions(
                [item.features for item in request.transactions]
            ),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/transactions/score")
def score_raw_transaction(request: RawTransactionRequest):
    """Derive behavioural features from prior transaction history and score this event."""
    try:
        return transaction_history.score_and_record(
            request.model_dump(), scorer=score_transaction
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
