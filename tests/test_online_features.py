from datetime import datetime, timedelta, timezone

from src.online_features import SQLiteTransactionHistory


def make_transaction(timestamp, amount=20.0, card_token="test-card-1"):
    return {
        "card_token": card_token,
        "timestamp": timestamp,
        "amount": amount,
        "merchant": "example merchant",
        "category": "grocery_pos",
        "state": "NY",
        "cardholder_lat": 40.0,
        "cardholder_long": -74.0,
        "merchant_lat": 40.1,
        "merchant_long": -74.1,
        "city_population": 10000,
    }


def test_online_features_use_previous_transactions_only(tmp_path):
    store = SQLiteTransactionHistory(tmp_path / "history.db", hash_salt="unit-test-salt")
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    first = store.score_and_record(
        make_transaction(start, amount=40.0),
        scorer=lambda features: {"features": features},
    )
    assert first["features"]["card_txn_count_1h"] == 0
    assert first["features"]["card_txn_count_24h"] == 0
    assert first["features"]["card_amount_mean_24h"] is None

    second = store.score_and_record(
        make_transaction(start + timedelta(minutes=30), amount=80.0),
        scorer=lambda features: {"features": features},
    )
    assert second["features"]["card_txn_count_1h"] == 1
    assert second["features"]["card_txn_count_24h"] == 1
    assert second["features"]["card_amount_mean_24h"] == 40.0
    assert second["features"]["amount_to_card_mean_24h"] == 2.0


def test_online_history_is_separated_by_card_token(tmp_path):
    store = SQLiteTransactionHistory(tmp_path / "history.db", hash_salt="unit-test-salt")
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    store.score_and_record(
        make_transaction(start, amount=40.0, card_token="card-a"),
        scorer=lambda features: {"features": features},
    )

    result = store.score_and_record(
        make_transaction(start + timedelta(minutes=5), amount=80.0, card_token="card-b"),
        scorer=lambda features: {"features": features},
    )
    assert result["features"]["card_txn_count_1h"] == 0
    assert result["features"]["card_amount_mean_24h"] is None
