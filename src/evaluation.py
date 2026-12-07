import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def calculate_metrics(y_true, probabilities, threshold: float = 0.5) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def select_threshold(
    y_true, probabilities, minimum_recall: float = 0.95
) -> float:
    """Choose the highest-precision threshold that meets a recall floor.

    If several thresholds have the same best precision, choose the highest
    threshold, which yields fewer predicted positives while preserving that
    precision and the requested recall floor.
    """
    if not 0 <= minimum_recall <= 1:
        raise ValueError("minimum_recall must be between 0 and 1.")
    labels = np.asarray(y_true)
    scores = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError("y_true and probabilities must be one-dimensional and equal length.")
    if len(labels) == 0:
        raise ValueError("Cannot select a threshold from empty data.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if not np.isin(labels, [0, 1]).all() or not np.any(labels == 1):
        raise ValueError("Threshold selection requires binary labels with positive examples.")

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    eligible = recall[:-1] >= minimum_recall
    if not eligible.any():
        raise ValueError("No threshold satisfies the requested minimum recall.")

    best_precision = precision[:-1][eligible].max()
    best_indices = np.flatnonzero(eligible & (precision[:-1] == best_precision))
    return float(thresholds[best_indices[-1]])


def save_comparison_evaluation(
    y_true,
    probabilities_by_model: dict[str, np.ndarray],
    metrics: dict,
    output_dir: str | Path,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    model_metrics = metrics["test"]["models"]
    names = list(probabilities_by_model)
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(6 * (len(names) + 1), 4.5))
    for axis, name in zip(axes[:-1], names):
        matrix = np.asarray(model_metrics[name]["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(f"{name} confusion matrix\nthreshold={model_metrics[name]['threshold']:.5f}")
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")
        axis.set_xticks([0, 1], ["Legitimate", "Fraud"])
        axis.set_yticks([0, 1], ["Legitimate", "Fraud"])
        for (row, col), value in np.ndenumerate(matrix):
            axis.text(col, row, str(value), ha="center", va="center")

    roc_axis = axes[-1]
    for name, probabilities in probabilities_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        roc_axis.plot(fpr, tpr, label=f"{name} AUC={model_metrics[name]['roc_auc']:.4f}")
    roc_axis.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    roc_axis.set_title("ROC curves")
    roc_axis.set_xlabel("False positive rate")
    roc_axis.set_ylabel("True positive rate")
    roc_axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "evaluation.png", dpi=150)
    plt.close(fig)
