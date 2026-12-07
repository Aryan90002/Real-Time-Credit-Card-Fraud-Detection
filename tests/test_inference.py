import numpy as np
import pytest

from src.inference import score_transaction, score_transactions


class RecordingProbabilityModel:
    def __init__(self):
        self.batch_sizes = []

    def predict_proba(self, frame):
        self.batch_sizes.append(len(frame))
        probabilities = frame["amount"].to_numpy(dtype=float) / 100
        return np.column_stack((1 - probabilities, probabilities))


def test_vectorized_batch_probabilities_match_individual_scoring_in_order():
    records = [
        {"amount": 10.0, "merchant": "demo-a"},
        {"amount": 75.0, "merchant": "demo-b"},
        {"amount": 90.0, "merchant": "demo-c"},
    ]
    model = RecordingProbabilityModel()
    bundle = {"model": model, "features": ["amount", "merchant"], "threshold": 0.75}

    individual = [score_transaction(row, bundle=bundle) for row in records]
    model.batch_sizes.clear()
    batched = score_transactions(records, bundle=bundle)

    assert model.batch_sizes == [3]
    assert [row["fraud_probability"] for row in batched] == [
        row["fraud_probability"] for row in individual
    ]
    assert [row["prediction"] for row in batched] == [
        row["prediction"] for row in individual
    ]
    assert [row["threshold"] for row in batched] == [0.75] * 3
    assert [row["prediction"] for row in batched] == [
        "legitimate", "fraud", "fraud"
    ]


def test_vectorized_batch_reports_missing_feature_index():
    model = RecordingProbabilityModel()
    bundle = {"model": model, "features": ["amount", "merchant"], "threshold": 0.5}

    with pytest.raises(ValueError, match="index 1.*merchant"):
        score_transactions(
            [{"amount": 10, "merchant": "demo"}, {"amount": 20}], bundle=bundle
        )

    assert model.batch_sizes == []


def test_vectorized_batch_rejects_empty_input():
    with pytest.raises(ValueError, match="At least one transaction"):
        score_transactions([], bundle={"model": RecordingProbabilityModel(), "features": []})
