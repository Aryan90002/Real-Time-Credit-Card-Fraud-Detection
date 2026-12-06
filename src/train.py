import argparse
import json
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from src.config import ARTIFACT_DIR, DEFAULT_DATA_PATH, DEFAULT_THRESHOLD, RANDOM_STATE
from src.data import load_dataset
from src.evaluation import calculate_metrics, save_evaluation
from src.models import build_model


def train(data_path: str | Path, target: str = "Class", threshold: float = DEFAULT_THRESHOLD):
    X, y = load_dataset(data_path, target=target)
    if y.nunique() != 2:
        raise ValueError("Training requires both legitimate (0) and fraud (1) examples.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    model = build_model(X_train, y_train, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test.to_numpy(), probabilities, threshold)
    metrics.update({
        "dataset_rows": int(len(X)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fraud_rows": int(y.sum()),
        "feature_columns": list(X.columns),
        "target_column": target,
        "model": "SMOTE + soft-voting XGBoost/Random Forest",
    })

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "features": list(X.columns), "threshold": threshold},
        ARTIFACT_DIR / "fraud_model.joblib",
    )
    save_evaluation(y_test.to_numpy(), probabilities, metrics, ARTIFACT_DIR)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the fraud detection ensemble.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to labeled CSV dataset")
    parser.add_argument("--target", default="Class", help="Binary target column (1 = fraud)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Fraud probability threshold")
    args = parser.parse_args()
    metrics = train(args.data, args.target, args.threshold)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
