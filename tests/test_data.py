import pandas as pd
import pytest

from src.data import load_dataset


def test_load_dataset(tmp_path):
    path = tmp_path / "transactions.csv"
    pd.DataFrame({"amount": [10, 20, 30], "Class": [0, 1, 0]}).to_csv(path, index=False)
    X, y = load_dataset(path, target="Class")
    assert list(X.columns) == ["amount"]
    assert y.tolist() == [0, 1, 0]


def test_missing_target_fails(tmp_path):
    path = tmp_path / "transactions.csv"
    pd.DataFrame({"amount": [10, 20]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Target column"):
        load_dataset(path, target="is_fraud")
