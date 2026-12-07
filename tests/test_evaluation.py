import numpy as np
import pytest

from src.evaluation import calculate_metrics, select_threshold


def test_metrics_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.05, 0.2, 0.8, 0.95])
    metrics = calculate_metrics(y_true, probabilities, threshold=0.5)
    assert metrics["roc_auc"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]


def test_threshold_selection_maximizes_precision_under_recall_floor():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.6, 0.8, 0.55, 0.65, 0.85, 0.95])

    threshold = select_threshold(y_true, probabilities, minimum_recall=0.75)
    selected = calculate_metrics(y_true, probabilities, threshold=threshold)

    assert threshold == pytest.approx(0.65)
    assert selected["precision"] == pytest.approx(0.75)
    assert selected["recall"] >= 0.75


def test_threshold_selection_rejects_impossible_recall_floor():
    with pytest.raises(ValueError, match="between 0 and 1"):
        select_threshold([0, 1], [0.2, 0.8], minimum_recall=1.1)
