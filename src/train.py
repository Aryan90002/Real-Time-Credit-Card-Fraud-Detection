import argparse
import json
from pathlib import Path

import joblib

from src.config import ARTIFACT_DIR, DEFAULT_DATA_PATH, RANDOM_STATE
from src.data import load_chronological_split, load_dataset_with_history
from src.evaluation import (
    calculate_metrics,
    save_comparison_evaluation,
    select_threshold,
)
from src.models import build_model


def _check_feature_columns(reference, candidate, split_name: str):
    missing = set(reference.columns) - set(candidate.columns)
    extra = set(candidate.columns) - set(reference.columns)
    if missing or extra:
        raise ValueError(
            f"Train/{split_name} feature columns do not match. "
            f"Missing: {sorted(missing)}; extra: {sorted(extra)}"
        )
    return candidate.loc[:, reference.columns]


def _validate_class_support(y, split_name: str):
    if y.nunique() != 2:
        raise ValueError(f"{split_name} partition must contain both target classes.")


def train(
    data_path: str | Path = DEFAULT_DATA_PATH,
    target: str = "is_fraud",
    test_data_path: str | Path = "data/fraudTest.csv",
    minimum_recall: float = 0.95,
):
    """Train chronologically, select cutoffs on validation, then test once."""
    if not 0 <= minimum_recall <= 1:
        raise ValueError("minimum_recall must be between 0 and 1.")

    X_train, y_train, X_validation, y_validation = load_chronological_split(
        data_path, target=target, train_fraction=0.8
    )
    X_validation = _check_feature_columns(X_train, X_validation, "validation")
    _validate_class_support(y_train, "Training")
    _validate_class_support(y_validation, "Validation")

    # The external test follows the full labeled train period chronologically.
    # Its history features can use prior transactions from both train and validation
    # periods, but neither the labels nor test features participate in model fitting
    # or threshold selection.
    X_test, y_test = load_dataset_with_history(
        test_data_path, history_path=data_path, target=target
    )
    X_test = _check_feature_columns(X_train, X_test, "test")
    _validate_class_support(y_test, "Test")

    model = build_model(X_train, y_train, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    validation_probabilities = {
        "ensemble": model.predict_proba(X_validation)[:, 1],
        "random_forest": model.named_estimators_["random_forest"].predict_proba(
            X_validation
        )[:, 1],
    }
    selected_thresholds = {
        name: select_threshold(
            y_validation.to_numpy(), probabilities, minimum_recall=minimum_recall
        )
        for name, probabilities in validation_probabilities.items()
    }
    validation_metrics = {
        name: calculate_metrics(
            y_validation.to_numpy(), probabilities, threshold=selected_thresholds[name]
        )
        for name, probabilities in validation_probabilities.items()
    }

    # FraudTest is scored once after all thresholds have been selected.
    test_probabilities = {
        "ensemble": model.predict_proba(X_test)[:, 1],
        "random_forest": model.named_estimators_["random_forest"].predict_proba(
            X_test
        )[:, 1],
    }
    test_metrics = {
        name: calculate_metrics(
            y_test.to_numpy(), probabilities, threshold=selected_thresholds[name]
        )
        for name, probabilities in test_probabilities.items()
    }

    rf_fpr = test_metrics["random_forest"]["false_positive_rate"]
    ensemble_fpr = test_metrics["ensemble"]["false_positive_rate"]
    fpr_reduction_vs_rf = (
        100 * (rf_fpr - ensemble_fpr) / rf_fpr if rf_fpr > 0 else None
    )

    train_timestamps = X_train.attrs.get("timestamp_range")
    validation_timestamps = X_validation.attrs.get("timestamp_range")
    test_timestamps = X_test.attrs.get("timestamp_range")
    metrics = {
        "threshold_selection": {
            "method": "maximize precision subject to validation recall >= minimum_recall",
            "minimum_recall": float(minimum_recall),
            "thresholds": selected_thresholds,
            "thresholds_selected_using": "fraudTrain.csv final chronological 20% only",
            "fraudTest_used_for_threshold_selection": False,
            "baseline_threshold_selected_independently": True,
        },
        "split": {
            "strategy": "chronological first 80% train / final 20% validation",
            "training_rows": int(len(X_train)),
            "validation_rows": int(len(X_validation)),
            "test_rows": int(len(X_test)),
            "training_timestamp_range": train_timestamps,
            "validation_timestamp_range": validation_timestamps,
            "test_timestamp_range": test_timestamps,
            "training_csv": str(data_path),
            "test_csv": str(test_data_path),
        },
        "validation": {"models": validation_metrics},
        "test": {
            "evaluated_once_after_threshold_selection": True,
            "models": test_metrics,
            "ensemble_false_positive_rate_reduction_vs_random_forest_pct": (
                round(float(fpr_reduction_vs_rf), 3)
                if fpr_reduction_vs_rf is not None
                else None
            ),
        },
        "model": "SMOTE + stacked XGBoost/Random Forest with Logistic Regression meta-learner",
        "training_details": {
            "preprocessing_fit_scope": "training partition; fold-local in stacking CV",
            "smote_fit_scope": "training folds only",
            "historical_features": "strictly prior card transactions only",
            "random_state": RANDOM_STATE,
        },
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": list(X_train.columns),
            "threshold": selected_thresholds["ensemble"],
            "threshold_selection": metrics["threshold_selection"],
        },
        ARTIFACT_DIR / "fraud_model.joblib",
    )
    save_comparison_evaluation(
        y_test.to_numpy(), test_probabilities, metrics, ARTIFACT_DIR
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train chronologically, select a recall-constrained threshold, and evaluate once."
    )
    parser.add_argument(
        "--data", default=str(DEFAULT_DATA_PATH), help="Path to labeled Sparkov training CSV"
    )
    parser.add_argument(
        "--test-data",
        default="data/fraudTest.csv",
        help="Untouched later-period CSV used for final evaluation",
    )
    parser.add_argument("--target", default="is_fraud", help="Binary target column")
    parser.add_argument(
        "--minimum-recall",
        type=float,
        default=0.95,
        help="Minimum validation recall required during threshold selection",
    )
    args = parser.parse_args()
    metrics = train(
        data_path=args.data,
        target=args.target,
        test_data_path=args.test_data,
        minimum_recall=args.minimum_recall,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
