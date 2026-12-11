"""Score one labeled fraud row from fraudTest.csv against the running local API.

Run from the repository root:
    python scripts/test_known_fraud.py
Requires data/fraudTrain.csv, data/fraudTest.csv, a trained model, and the API.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import requests

# Allow running this file directly from the repository root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_dataset_with_history  # noqa: E402


def json_safe_features(row: pd.Series) -> dict:
    result = {}
    for key, value in row.items():
        if pd.isna(value):
            result[key] = None
        elif hasattr(value, "item"):
            result[key] = value.item()
        else:
            result[key] = value
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", default="data/fraudTrain.csv")
    parser.add_argument("--test-data", default="data/fraudTest.csv")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    train_path = ROOT / args.train_data
    test_path = ROOT / args.test_data
    if not train_path.exists() or not test_path.exists():
        print("Dataset files not found. Expected:")
        print(f"  {train_path}")
        print(f"  {test_path}")
        return 2

    print("Loading the labeled test set and building features using prior training history...")
    X_test, y_test = load_dataset_with_history(test_path, train_path, target="is_fraud")

    fraud_positions = y_test[y_test == 1].index
    legit_positions = y_test[y_test == 0].index
    if len(fraud_positions) == 0 or len(legit_positions) == 0:
        print("The test CSV must contain both fraud (1) and legitimate (0) rows.")
        return 2

    try:
        health = requests.get(f"{args.api_url.rstrip('/')}/health", timeout=5)
        health.raise_for_status()
        if health.json().get("status") != "ready":
            print("API is reachable, but the trained model is not ready.")
            return 2
    except requests.RequestException as exc:
        print(f"Cannot reach the API at {args.api_url}: {exc}")
        return 2

    # One real labeled fraud example and one legitimate control example.
    samples = [
        ("Known fraud", int(fraud_positions[0]), 1),
        ("Legitimate control", int(legit_positions[0]), 0),
    ]

    all_correct = True
    for label, position, actual in samples:
        payload = {"features": json_safe_features(X_test.iloc[position])}
        try:
            response = requests.post(
                f"{args.api_url.rstrip('/')}/predict", json=payload, timeout=20
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            print(f"{label}: API request failed: {exc}")
            return 2

        predicted = result["prediction"]
        correct = (predicted == "fraud") == bool(actual)
        all_correct = all_correct and correct
        print(f"\n{label} (test row {position})")
        print(f"  Actual label:       {'fraud' if actual else 'legitimate'}")
        print(f"  Model prediction:   {predicted}")
        print(f"  Fraud probability: {result['fraud_probability']:.2%}")
        print(f"  Decision threshold:{result['threshold']:.2%}")
        print(f"  Match:              {'PASS' if correct else 'MISMATCH'}")

    print("\nNote: This is a two-row smoke test, not a model performance evaluation.")
    return 0 if all_correct else 1


if __name__ == "__main__":
    raise SystemExit(main())
