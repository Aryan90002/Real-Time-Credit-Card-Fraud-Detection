from fastapi.testclient import TestClient

from api.main import app, transaction_history


client = TestClient(app)


def test_health_reports_missing_model_before_training():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in {"ready", "model_not_trained"}


def test_raw_transaction_endpoint_validates_and_delegates(monkeypatch):
    def fake_score_and_record(transaction, scorer):
        assert transaction["card_token"] == "test-token"
        return {
            "prediction": "legitimate",
            "fraud_probability": 0.02,
            "feature_engineering_ms": 0.5,
            "inference_ms": 1.2,
            "total_processing_ms": 1.8,
        }

    monkeypatch.setattr(transaction_history, "score_and_record", fake_score_and_record)
    payload = {
        "card_token": "test-token",
        "timestamp": "2025-01-01T10:00:00Z",
        "amount": 25.5,
        "merchant": "sample merchant",
        "category": "grocery_pos",
        "state": "NY",
        "cardholder_lat": 40.0,
        "cardholder_long": -74.0,
        "merchant_lat": 40.1,
        "merchant_long": -74.1,
        "city_population": 10000,
    }
    response = client.post("/transactions/score", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == "legitimate"


def test_raw_transaction_endpoint_rejects_invalid_coordinates():
    payload = {
        "card_token": "test-token",
        "timestamp": "2025-01-01T10:00:00Z",
        "amount": 25.5,
        "merchant": "sample merchant",
        "category": "grocery_pos",
        "state": "NY",
        "cardholder_lat": 140.0,
        "cardholder_long": -74.0,
        "merchant_lat": 40.1,
        "merchant_long": -74.1,
        "city_population": 10000,
    }
    response = client.post("/transactions/score", json=payload)
    assert response.status_code == 422
