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


def test_batch_prediction_preserves_order_and_response_shape(monkeypatch):
    calls = []

    def fake_score_transactions(records):
        calls.append(records)
        return [
            {
                "fraud_probability": value["amount"] / 100,
                "threshold": 0.5,
                "prediction": "fraud" if value["amount"] >= 50 else "legitimate",
                "inference_ms": 0.1,
            }
            for value in records
        ]

    monkeypatch.setattr("api.main.score_transactions", fake_score_transactions)
    records = [{"amount": 10}, {"amount": 60}, {"amount": 30}]
    response = client.post(
        "/predict/batch",
        json={"transactions": [{"features": row} for row in records]},
    )

    assert response.status_code == 200
    assert calls == [records]
    body = response.json()
    assert body["count"] == 3
    assert [item["fraud_probability"] for item in body["results"]] == [0.1, 0.6, 0.3]
    assert [item["prediction"] for item in body["results"]] == [
        "legitimate", "fraud", "legitimate"
    ]
    assert all(set(item) == {
        "fraud_probability", "threshold", "prediction", "inference_ms"
    } for item in body["results"])


def test_batch_prediction_validates_transaction_count():
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
    too_many = [{"features": {"amount": 1}} for _ in range(501)]
    assert client.post(
        "/predict/batch", json={"transactions": too_many}
    ).status_code == 422
