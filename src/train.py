import argparse
import json
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from src.config import ARTIFACT_DIR, DEFAULT_DATA_PATH, DEFAULT_THRESHOLD, RANDOM_STATE
from src.data import load_dataset, load_dataset_with_history
from src.evaluation import calculate_metrics, save_evaluation
from src.models import build_model


def train(
    data_path: str | Path,
    target: str = "is_fraud",
    threshold: float = DEFAULT_THRESHOLD,
    test_data_path: str | Path | None = None,
):
    X, y = load_dataset(data_path, target=target)
    if y.nunique() != 2:
        raise ValueError("Training requires both legitimate (0) and fraud (1) examples.")

    if test_data_path:
        X_train, y_train = X, y
        X_test, y_test = load_dataset_with_history(
            test_data_path, history_path=data_path, target=target
        )
        missing = set(X_train.columns) - set(X_test.columns)
        extra = set(X_test.columns) - set(X_train.columns)
        if missing or extra:
            raise ValueError(
                f"Train/test feature columns do not match. Missing: {sorted(missing)}; "
                f"extra: {sorted(extra)}"
            )
        X_test = X_test.loc[:, X_train.columns]
        split_strategy = "independent chronological test CSV with training-period history"
    else:
        temporal_split = bool(X.attrs.get("temporal_ordered", False))
        if temporal_split:
            split_at = int(len(X) * 0.8)
            X_train, X_test = X.iloc[:split_at], X.iloc[split_at:]
            y_train, y_test = y.iloc[:split_at], y.iloc[split_at:]
            split_strategy = "chronological 80/20 within training CSV"
            if y_train.nunique() != 2 or y_test.nunique() != 2:
                raise ValueError(
                    "Chronological split must contain both classes in train and test. "
                    "Check the time range or use a dataset with more fraud examples."
                )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
            )
            split_strategy = "stratified random 80/20"

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Both train and test partitions must contain both classes.")

    model = build_model(X_train, y_train, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    y_test_array = y_test.to_numpy()
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test_array, probabilities, threshold)

    baseline_metrics = {}
    for name in ("xgboost", "random_forest"):
        base_probabilities = model.named_estimators_[name].predict_proba(X_test)[:, 1]
        baseline_metrics[name] = calculate_metrics(y_test_array, base_probabilities, threshold)

    rf_fpr = baseline_metrics["random_forest"]["false_positive_rate"]
    if rf_fpr > 0:
        metrics["false_positive_rate_reduction_vs_random_forest_pct"] = round(
            100 * (rf_fpr - metrics["false_positive_rate"]) / rf_fpr, 3
        )
    else:
        metrics["false_positive_rate_reduction_vs_random_forest_pct"] = None
    metrics["base_model_metrics"] = baseline_metrics

    metrics.update({
        "dataset_rows": int(len(X_train)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fraud_rows": int(y_train.sum()),
        "test_fraud_rows": int(y_test.sum()),
        "feature_columns": list(X_train.columns),
        "target_column": target,
        "split_strategy": split_strategy,
        "test_data_path": str(test_data_path) if test_data_path else None,
        "model": "SMOTE + stacked XGBoost/Random Forest with Logistic Regression meta-learner",
    })

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "features": list(X_train.columns), "threshold": threshold},
        ARTIFACT_DIR / "fraud_model.joblib",
    )
    save_evaluation(y_test_array, probabilities, metrics, ARTIFACT_DIR)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the fraud detection ensemble.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to labeled training CSV")
    parser.add_argument("--test-data", default=None, help="Optional independent labeled test CSV")
    parser.add_argument("--target", default="is_fraud", help="Binary target column (1 = fraud)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Fraud probability threshold")
    args = parser.parse_args()
    metrics = train(args.data, args.target, args.threshold, args.test_data)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
