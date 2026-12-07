"""Expanding chronological validation for the Random Forest fraud baseline."""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data import load_chronological_window
from src.evaluation import calculate_metrics, select_threshold
from src.models import build_random_forest_pipeline


MINIMUM_RECALL = 0.95
ROLLING_WINDOWS = (
    ("window_1", 0.50, 0.60, 0.70),
    ("window_2", 0.60, 0.70, 0.80),
    ("window_3", 0.70, 0.80, 0.90),
)


def cyclical_month_features(frame):
    """Replace ordinal month with month-of-year sine/cosine features."""
    if "month" not in frame.columns:
        raise ValueError("Expected the engineered 'month' feature.")
    months = frame["month"].to_numpy(dtype=float)
    result = frame.drop(columns=["month"]).copy()
    angle = 2 * np.pi * (months - 1) / 12
    result["month_sin"] = np.sin(angle)
    result["month_cos"] = np.cos(angle)
    return result


def _with_month_encoding(X_train, X_calibration, X_evaluation, encoding):
    frames = (X_train, X_calibration, X_evaluation)
    if encoding == "ordinal_month":
        return tuple(frame.copy() for frame in frames)
    if encoding == "cyclical_month":
        return tuple(cyclical_month_features(frame) for frame in frames)
    raise ValueError(f"Unknown month encoding: {encoding}")


def _partition_info(name, X, y, fraction):
    timestamps = X.attrs.get("timestamp_range", {})
    return {
        "name": name,
        "fraction_end": fraction,
        "rows": int(len(X)),
        "fraud_rows": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "timestamp_range": timestamps,
    }


def run_rolling_validation(
    data_path: str | Path = "data/fraudTrain.csv",
    output_dir: str | Path | None = None,
) -> dict:
    """Run three expanding RF windows and save reports to a unique directory.

    The input path is the only data source. Calibration selects each model's
    threshold; the immediately following evaluation period is scored once.
    """
    source = Path(data_path)
    if source.name.lower() != "fraudtrain.csv":
        raise ValueError("Rolling validation must use fraudTrain.csv only.")

    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = Path("artifacts") / f"rolling_validation_{stamp}"
    else:
        destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)

    results = []
    window_reports = []
    total_started = time.perf_counter()

    for window_name, train_end, calibration_end, evaluation_end in ROLLING_WINDOWS:
        (
            X_train,
            y_train,
            X_calibration,
            y_calibration,
            X_evaluation,
            y_evaluation,
        ) = load_chronological_window(
            source,
            train_end_fraction=train_end,
            calibration_end_fraction=calibration_end,
            evaluation_end_fraction=evaluation_end,
        )

        window_report = {
            "name": window_name,
            "training": _partition_info("training", X_train, y_train, train_end),
            "calibration": _partition_info(
                "calibration", X_calibration, y_calibration, calibration_end
            ),
            "evaluation": _partition_info(
                "evaluation", X_evaluation, y_evaluation, evaluation_end
            ),
            "models": {},
        }

        for encoding in ("ordinal_month", "cyclical_month"):
            X_fit, X_cal, X_eval = _with_month_encoding(
                X_train, X_calibration, X_evaluation, encoding
            )
            estimator = build_random_forest_pipeline(X_fit, y_train)

            fit_started = time.perf_counter()
            estimator.fit(X_fit, y_train)
            fit_seconds = time.perf_counter() - fit_started

            calibration_probabilities = estimator.predict_proba(X_cal)[:, 1]
            threshold = select_threshold(
                y_calibration.to_numpy(),
                calibration_probabilities,
                minimum_recall=MINIMUM_RECALL,
            )
            calibration_metrics = calculate_metrics(
                y_calibration.to_numpy(),
                calibration_probabilities,
                threshold=threshold,
            )

            evaluation_probabilities = estimator.predict_proba(X_eval)[:, 1]
            evaluation_metrics = calculate_metrics(
                y_evaluation.to_numpy(),
                evaluation_probabilities,
                threshold=threshold,
            )
            record = {
                "window": window_name,
                "month_encoding": encoding,
                "threshold": threshold,
                "minimum_calibration_recall": MINIMUM_RECALL,
                "training_rows": int(len(X_fit)),
                "calibration_rows": int(len(X_cal)),
                "evaluation_rows": int(len(X_eval)),
                "fit_seconds": round(float(fit_seconds), 3),
                "calibration_metrics": calibration_metrics,
                "evaluation_metrics": evaluation_metrics,
            }
            results.append(record)
            window_report["models"][encoding] = record

            del estimator, calibration_probabilities, evaluation_probabilities
            del X_fit, X_cal, X_eval

        window_reports.append(window_report)
        del X_train, y_train, X_calibration, y_calibration, X_evaluation, y_evaluation

    report = {
        "data_source": str(source),
        "test_dataset_used": False,
        "threshold_policy": "maximize calibration precision subject to recall >= 0.95",
        "rolling_window_policy": "expanding chronological train; following calibration; immediately subsequent evaluation",
        "random_forest_configuration": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_leaf": 2,
            "class_weight": "balanced_subsample",
            "smote": "existing project ratio rule; fit on training partition only",
            "random_state": 42,
        },
        "month_encoding_comparison": {
            "ordinal_month": "existing integer month feature retained",
            "cyclical_month": "integer month replaced by sin/cos using 2*pi*(month-1)/12",
        },
        "feature_leakage_controls": {
            "training_history": "training transactions strictly earlier than each row",
            "calibration_history": "training plus earlier calibration transactions",
            "evaluation_history": "training, calibration, and earlier evaluation transactions",
            "preprocessing_fit": "training partition only",
            "smote_fit": "training partition only",
            "evaluation_used_for_threshold_selection": False,
        },
        "total_elapsed_seconds": round(float(time.perf_counter() - total_started), 3),
        "windows": window_reports,
    }

    (destination / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (destination / "metrics.csv").open("w", newline="", encoding="utf-8") as csv_file:
        columns = [
            "window",
            "month_encoding",
            "threshold",
            "minimum_calibration_recall",
            "training_rows",
            "calibration_rows",
            "evaluation_rows",
            "calibration_precision",
            "calibration_recall",
            "calibration_f1",
            "evaluation_precision",
            "evaluation_recall",
            "evaluation_f1",
            "evaluation_roc_auc",
            "evaluation_average_precision",
            "evaluation_false_positive_rate",
            "evaluation_true_positives",
            "evaluation_false_negatives",
            "evaluation_false_positives",
            "evaluation_true_negatives",
            "fit_seconds",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for row in results:
            calibration = row["calibration_metrics"]
            evaluation = row["evaluation_metrics"]
            writer.writerow({
                "window": row["window"],
                "month_encoding": row["month_encoding"],
                "threshold": row["threshold"],
                "minimum_calibration_recall": row["minimum_calibration_recall"],
                "training_rows": row["training_rows"],
                "calibration_rows": row["calibration_rows"],
                "evaluation_rows": row["evaluation_rows"],
                "calibration_precision": calibration["precision"],
                "calibration_recall": calibration["recall"],
                "calibration_f1": calibration["f1"],
                "evaluation_precision": evaluation["precision"],
                "evaluation_recall": evaluation["recall"],
                "evaluation_f1": evaluation["f1"],
                "evaluation_roc_auc": evaluation["roc_auc"],
                "evaluation_average_precision": evaluation["average_precision"],
                "evaluation_false_positive_rate": evaluation["false_positive_rate"],
                "evaluation_true_positives": evaluation["true_positives"],
                "evaluation_false_negatives": evaluation["false_negatives"],
                "evaluation_false_positives": evaluation["false_positives"],
                "evaluation_true_negatives": evaluation["true_negatives"],
                "fit_seconds": row["fit_seconds"],
            })

    report["report_directory"] = str(destination)
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Run expanding-window Random Forest validation using fraudTrain.csv only."
    )
    parser.add_argument("--data", default="data/fraudTrain.csv")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="New, non-existing report directory; defaults to a timestamped artifacts directory",
    )
    args = parser.parse_args()
    report = run_rolling_validation(args.data, args.output_dir)
    print(json.dumps({
        "report_directory": report["report_directory"],
        "window_count": len(report["windows"]),
        "model_run_count": sum(len(window["models"]) for window in report["windows"]),
        "total_elapsed_seconds": report["total_elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
