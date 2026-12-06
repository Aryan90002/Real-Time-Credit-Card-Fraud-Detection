import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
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
    }


def save_evaluation(y_true, probabilities, metrics: dict, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    predictions = (probabilities >= metrics["threshold"]).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, probabilities)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].imshow(matrix, cmap="Blues")
    axes[0].set_title("Confusion matrix")
    axes[0].set_xlabel("Predicted label")
    axes[0].set_ylabel("True label")
    axes[0].set_xticks([0, 1], ["Legitimate", "Fraud"])
    axes[0].set_yticks([0, 1], ["Legitimate", "Fraud"])
    for (row, col), value in __import__("numpy").ndenumerate(matrix):
        axes[0].text(col, row, str(value), ha="center", va="center")

    axes[1].plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    axes[1].plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    axes[1].set_title("ROC curve")
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "evaluation.png", dpi=150)
    plt.close(fig)
