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


def score_transaction(features: dict, bundle: dict | None = None) -> dict:
    model_bundle = bundle if bundle is not None else load_model_bundle()
    expected = model_bundle["features"]
    missing = [name for name in expected if name not in features]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")

    values = {
        name: np.nan if features[name] is None else features[name]
        for name in expected
    }
    row = pd.DataFrame([values], columns=expected)
    started = perf_counter()
    probability = float(model_bundle["model"].predict_proba(row)[0, 1])
    elapsed_ms = (perf_counter() - started) * 1000
    threshold = float(model_bundle.get("threshold", 0.5))
    return {
        "fraud_probability": probability,
        "threshold": threshold,
        "prediction": "fraud" if probability >= threshold else "legitimate",
        "inference_ms": round(elapsed_ms, 3),
    }
