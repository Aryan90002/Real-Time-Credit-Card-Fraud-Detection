import numpy as np
from src.evaluation import calculate_metrics


def test_metrics_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.05, 0.2, 0.8, 0.95])
    metrics = calculate_metrics(y_true, probabilities, threshold=0.5)
    assert metrics["roc_auc"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
