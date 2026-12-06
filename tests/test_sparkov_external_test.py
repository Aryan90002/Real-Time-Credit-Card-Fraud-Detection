import pandas as pd

from src.data import load_dataset_with_history


def _frame(times, amounts, labels):
    count = len(times)
    return pd.DataFrame({
        "trans_date_trans_time": times,
        "cc_num": [111] * count,
        "amt": amounts,
        "merchant": ["m1"] * count,
        "category": ["food"] * count,
        "lat": [40.0] * count,
        "long": [-74.0] * count,
        "city_pop": [1000] * count,
        "merch_lat": [40.1] * count,
        "merch_long": [-74.1] * count,
        "state": ["NY"] * count,
        "is_fraud": labels,
    })


def test_later_test_data_uses_training_history(tmp_path):
    train_path = tmp_path / "fraudTrain.csv"
    test_path = tmp_path / "fraudTest.csv"
    _frame(
        ["2019-01-01 00:00:00", "2019-01-01 00:30:00"],
        [10.0, 20.0],
        [0, 0],
    ).to_csv(train_path, index=False)
    _frame(
        ["2019-01-01 00:45:00", "2019-01-01 02:00:00"],
        [30.0, 40.0],
        [1, 0],
    ).to_csv(test_path, index=False)

    X_test, y_test = load_dataset_with_history(
        test_path, history_path=train_path, target="is_fraud"
    )

    assert y_test.tolist() == [1, 0]
    assert X_test.loc[0, "card_txn_count_1h"] == 2
    assert X_test.loc[0, "card_txn_count_24h"] == 2
    assert X_test.loc[0, "card_amount_mean_24h"] == 15.0
    assert X_test.loc[1, "card_txn_count_1h"] == 0
    assert X_test.loc[1, "card_txn_count_24h"] == 3
