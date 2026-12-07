from functools import lru_cache
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH


@lru_cache(maxsize=1)
def load_model_bundle(path: str | None = None):
    model_path = path or str(MODEL_PATH)
    try:
        bundle = joblib.load(model_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run: "
            "python -m src.train --data data/fraudTrain.csv "
            "--test-data data/fraudTest.csv"
        ) from exc
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError("Model artifact has an unexpected format. Please retrain the model.")
    return bundle


def score_transactions(features_list: list[dict], bundle: dict | None = None) -> list[dict]:
    """Score multiple feature records with one vectorized model call."""
    model_bundle = bundle if bundle is not None else load_model_bundle()
    expected = model_bundle["features"]
    if not features_list:
        raise ValueError("At least one transaction is required.")

    rows = []
    for index, features in enumerate(features_list):
        missing = [name for name in expected if name not in features]
        if missing:
            if len(features_list) == 1:
                raise ValueError(f"Missing required feature(s): {missing}")
            raise ValueError(
                f"Transaction at index {index} is missing required feature(s): {missing}"
            )
        rows.append({
            name: np.nan if features[name] is None else features[name]
            for name in expected
        })

    frame = pd.DataFrame(rows, columns=expected)
    started = perf_counter()
    probabilities = model_bundle["model"].predict_proba(frame)[:, 1]
    elapsed_per_record_ms = (perf_counter() - started) * 1000 / len(rows)
    threshold = float(model_bundle.get("threshold", 0.5))
    return [
        {
            "fraud_probability": float(probability),
            "threshold": threshold,
            "prediction": "fraud" if probability >= threshold else "legitimate",
            # Batch timing is amortized per record; the response schema is unchanged.
            "inference_ms": round(elapsed_per_record_ms, 3),
        }
        for probability in probabilities
    ]


def score_transaction(features: dict, bundle: dict | None = None) -> dict:
    """Score one feature record through the same prediction implementation."""
    return score_transactions([features], bundle=bundle)[0]
