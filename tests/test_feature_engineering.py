import numpy as np
import pandas as pd

from src.feature_engineering import TransactionFeatureEngineer


def test_amount_and_time_features_are_added():
    frame = pd.DataFrame({"Amount": [0.0, 9.0, 99.0], "Time": [0.0, 10.0, 100.0]})
    transformer = TransactionFeatureEngineer().fit(frame)
    transformed = transformer.transform(frame)

    assert "Amount_log1p" in transformed.columns
    assert "Amount_is_zero" in transformed.columns
    assert "Time_log1p" in transformed.columns
    assert transformed["Amount_is_zero"].tolist() == [1, 0, 0]
    assert np.isclose(transformed.loc[1, "Amount_log1p"], np.log1p(9.0))
