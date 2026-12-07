import pandas as pd

from src.data import load_chronological_split, load_chronological_window, load_dataset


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


def test_chronological_split_seeds_validation_with_only_prior_training_history(tmp_path):
    path = tmp_path / "fraudTrain.csv"
    count = 10
    frame = pd.DataFrame({
        "trans_date_trans_time": pd.date_range(
            "2019-01-01", periods=count, freq="30min"
        ).astype(str),
        "cc_num": [111] * count,
        "amt": [float(value) for value in range(10, 10 + count)],
        "merchant": ["m1"] * count,
        "category": ["food"] * count,
        "lat": [40.0] * count,
        "long": [-74.0] * count,
        "city_pop": [1000] * count,
        "merch_lat": [40.1] * count,
        "merch_long": [-74.1] * count,
        "state": ["NY"] * count,
        "is_fraud": [0, 1] * 5,
    })
    frame.to_csv(path, index=False)

    X_train, y_train, X_validation, y_validation = load_chronological_split(path)

    assert len(X_train) == 8
    assert len(X_validation) == 2
    assert y_train.tolist() == [0, 1, 0, 1, 0, 1, 0, 1]
    assert y_validation.tolist() == [0, 1]
    assert X_train.attrs["timestamp_range"]["end"] < X_validation.attrs["timestamp_range"]["start"]
    # The final training row sees its seven previous transactions, not the two future validation rows.
    assert X_train.loc[7, "card_txn_count_24h"] == 7
    # The first validation row sees all eight earlier training transactions.
    assert X_validation.loc[0, "card_txn_count_24h"] == 8
    assert X_validation.loc[0, "card_amount_mean_24h"] == 13.5
    # The second validation row also sees the first validation event, which is now prior.
    assert X_validation.loc[1, "card_txn_count_24h"] == 9
    assert X_validation.loc[1, "card_amount_mean_24h"] == 14.0


def test_rolling_window_features_use_only_prior_partition_history(tmp_path):
    path = tmp_path / "fraudTrain.csv"
    count = 10
    frame = pd.DataFrame({
        "trans_date_trans_time": pd.date_range(
            "2019-01-01", periods=count, freq="30min"
        ).astype(str),
        "cc_num": [111] * count,
        "amt": [float(value) for value in range(10, 10 + count)],
        "merchant": ["m1"] * count,
        "category": ["food"] * count,
        "lat": [40.0] * count,
        "long": [-74.0] * count,
        "city_pop": [1000] * count,
        "merch_lat": [40.1] * count,
        "merch_long": [-74.1] * count,
        "state": ["NY"] * count,
        "is_fraud": [0, 1] * 5,
    })
    frame.to_csv(path, index=False)

    X_train, y_train, X_cal, y_cal, X_eval, y_eval = load_chronological_window(
        path, train_end_fraction=0.6, calibration_end_fraction=0.8,
        evaluation_end_fraction=1.0,
    )

    assert (len(X_train), len(X_cal), len(X_eval)) == (6, 2, 2)
    assert y_train.nunique() == y_cal.nunique() == y_eval.nunique() == 2
    assert X_train.attrs["timestamp_range"]["end"] < X_cal.attrs["timestamp_range"]["start"]
    assert X_cal.attrs["timestamp_range"]["end"] < X_eval.attrs["timestamp_range"]["start"]
    assert X_train.loc[5, "card_txn_count_24h"] == 5
    assert X_cal.loc[0, "card_txn_count_24h"] == 6
    assert X_eval.loc[0, "card_txn_count_24h"] == 8
    assert X_eval.loc[1, "card_txn_count_24h"] == 9
