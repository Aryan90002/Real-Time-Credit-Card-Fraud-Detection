import numpy as np
import pandas as pd

from src.models import build_random_forest_pipeline
from src.rolling_validation import ROLLING_WINDOWS, cyclical_month_features


def test_cyclical_month_replaces_ordinal_feature():
    frame = pd.DataFrame({"amt": [1.0, 2.0], "month": [1, 12]})

    encoded = cyclical_month_features(frame)

    assert "month" not in encoded.columns
    assert np.isclose(encoded.loc[0, "month_sin"], 0.0)
    assert np.isclose(encoded.loc[0, "month_cos"], 1.0)
    assert np.isclose(encoded.loc[1, "month_sin"], -0.5)
    assert np.isclose(encoded.loc[1, "month_cos"], np.sqrt(3) / 2)


def test_expanding_windows_are_ordered_and_have_following_eval_periods():
    assert len(ROLLING_WINDOWS) == 3
    for _, train_end, calibration_end, evaluation_end in ROLLING_WINDOWS:
        assert 0 < train_end < calibration_end < evaluation_end <= 1
    assert ROLLING_WINDOWS[0][1] < ROLLING_WINDOWS[1][1] < ROLLING_WINDOWS[2][1]


def test_rolling_random_forest_keeps_existing_estimator_settings():
    X = pd.DataFrame({"amount": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 0, 1, 1])

    pipeline = build_random_forest_pipeline(X, y)

    forest = pipeline.named_steps["classifier"]
    assert forest.n_estimators == 300
    assert forest.max_depth is None
    assert forest.min_samples_leaf == 2
    assert forest.class_weight == "balanced_subsample"
    assert pipeline.named_steps["smote"].sampling_strategy == 1.0
