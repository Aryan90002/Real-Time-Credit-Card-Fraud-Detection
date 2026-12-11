"""Evaluate the existing trained model on the complete later-period fraudTest.csv.

This does not retrain the model or change its saved decision threshold.

Run from the repository root:
    .\.venv\Scripts\python.exe scripts\evaluate_test_set.py
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import ARTIFACT_DIR  # noqa: E402
from src.data import load_dataset_with_history  # noqa: E402
from src.evaluation import calculate_metrics  # noqa: E402
from src.inference import load_model_bundle  # noqa: E402


def evaluate(test_path: str, train_path: str, output_path: str | None = None) -> dict:
    test_csv = Path(test_path)
    train_csv = Path(train_path)
    if not test_csv.is_absolute():
        test_csv = ROOT / test_csv
    if not train_csv.is_absolute():
        train_csv = ROOT / train_csv

    if not train_csv.exists():
        raise FileNotFoundError(f"Training history CSV not found: {train_csv}")
    if not test_csv.exists():
        raise FileNotFoundError(f"Test CSV not found: {test_csv}")

    print("Loading the existing trained model...")
    bundle = load_model_bundle()
    expected_features = bundle["features"]
    threshold = float(bundle.get("threshold", 0.5))

    print("Building features for the complete test set using prior training history...")
    X_test, y_test = load_dataset_with_history(
        test_csv, history_path=train_csv, target="is_fraud"
    )

    missing = sorted(set(expected_features) - set(X_test.columns))
    extra = sorted(set(X_test.columns) - set(expected_features))
    if missing or extra:
        raise ValueError(
            f"Feature mismatch. Missing: {missing}; unexpected: {extra}"
        )
    X_test = X_test.loc[:, expected_features]

    if y_test.nunique() != 2:
        raise ValueError("The test set must contain both legitimate and fraud labels.")

    print(f"Scoring {len(X_test):,} transactions...")
    probabilities = bundle["model"].predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test.to_numpy(), probabilities, threshold=threshold)

    result = {
        "evaluation": "complete labeled test set",
        "training_history_csv": str(train_csv),
        "test_csv": str(test_csv),
        "model_threshold": threshold,
        "transactions_evaluated": int(len(y_test)),
        "actual_fraud_transactions": int((y_test == 1).sum()),
        "actual_legitimate_transactions": int((y_test == 0).sum()),
        "metrics": metrics,
        "note": (
            "This evaluates the existing model at its saved threshold. "
            "It does not retrain the model or select a new threshold."
        ),
    }

    destination = Path(output_path) if output_path else ARTIFACT_DIR / "test_set_evaluation.json"
    if not destination.is_absolute():
        destination = ROOT / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n========== FULL TEST-SET RESULTS ==========")
    print(f"Transactions evaluated: {len(y_test):,}")
    print(f"Saved decision threshold: {threshold:.4%}")
    print(f"Accuracy:  {((probabilities >= threshold) == y_test.to_numpy()).mean():.4%}")
    print(f"Precision: {metrics['precision']:.4%}")
    print(f"Recall:    {metrics['recall']:.4%}")
    print(f"F1-score:  {metrics['f1']:.4%}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.6f}")
    print(f"Average precision: {metrics['average_precision']:.6f}")
    print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
    print(np.asarray(metrics["confusion_matrix"]))
    print(f"\nTrue positives:  {metrics['true_positives']:,}")
    print(f"True negatives:  {metrics['true_negatives']:,}")
    print(f"False positives: {metrics['false_positives']:,}")
    print(f"False negatives: {metrics['false_negatives']:,}")
    print(f"\nDetailed results saved to: {destination}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the saved fraud model on the complete fraudTest.csv."
    )
    parser.add_argument("--train-data", default="data/fraudTrain.csv")
    parser.add_argument("--test-data", default="data/fraudTest.csv")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    evaluate(args.test_data, args.train_data, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
