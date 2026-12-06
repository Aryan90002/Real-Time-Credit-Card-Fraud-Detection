import pandas as pd

from src.data import load_dataset


def test_sparkov_features_use_only_prior_card_transactions(tmp_path):
    path = tmp_path / "fraudTrain.csv"
    frame = pd.DataFrame({
        "trans_date_trans_time": [
            "2019-01-01 00:30:00",
            "2019-01-01 02:00:00",
            "2019-01-01 00:00:00",
        ],
        "cc_num": [111, 111, 111],
        "amt": [10.0, 7.0, 5.0],
        "merchant": ["m1", "m2", "m1"],
        "category": ["food", "travel", "food"],
        "lat": [40.0, 40.0, 40.0],
        "long": [-74.0, -74.0, -74.0],
        "city_pop": [1000, 1000, 1000],
        "merch_lat": [40.1, 40.1, 40.1],
        "merch_long": [-74.1, -74.1, -74.1],
        "state": ["NY", "NY", "NY"],
        "is_fraud": [0, 1, 0],
        "first": ["A", "A", "A"],
        "last": ["B", "B", "B"],
        "street": ["private", "private", "private"],
    })
    frame.to_csv(path, index=False)

    X, y = load_dataset(path, target="is_fraud")

    assert X.attrs["temporal_ordered"] is True
    assert y.tolist() == [0, 0, 1]
    assert X.loc[1, "card_txn_count_1h"] == 1
    assert X.loc[2, "card_txn_count_1h"] == 0
    assert X.loc[2, "card_txn_count_24h"] == 2
    assert "cc_num" not in X.columns
    assert "first" not in X.columns
    assert "street" not in X.columns
    assert {"distance_km", "hour_sin", "amt_log1p"}.issubset(X.columns)
