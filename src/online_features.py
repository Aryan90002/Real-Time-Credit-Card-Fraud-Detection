import hashlib
import hmac
import math
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from src.config import TRANSACTION_DB_PATH


def _as_utc_datetime(value) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return 6371.0 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, value))))


class SQLiteTransactionHistory:
    """Store only an HMAC card token, timestamp, and amount for rolling features."""

    def __init__(self, db_path: str | Path = TRANSACTION_DB_PATH, hash_salt: str | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.hash_salt = hash_salt or os.getenv(
            "FRAUD_CARD_HASH_SALT", "local-development-only-change-before-deployment"
        )
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS card_history (
                    card_key TEXT NOT NULL,
                    event_time REAL NOT NULL,
                    amount REAL NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_card_history_time "
                "ON card_history(card_key, event_time)"
            )

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=30)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _card_key(self, card_token: str) -> str:
        return hmac.new(
            self.hash_salt.encode("utf-8"),
            str(card_token).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def score_and_record(self, transaction: dict, scorer: Callable[[dict], dict]) -> dict:
        """Build features from prior events, score, then append this event atomically."""
        started = time.perf_counter()
        event_time = _as_utc_datetime(transaction["timestamp"]).timestamp()
        amount = float(transaction["amount"])
        card_key = self._card_key(transaction["card_token"])

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM card_history WHERE card_key = ? AND event_time < ?",
                (card_key, event_time - 86400.0),
            )
            counts = connection.execute(
                """
                SELECT
                    SUM(CASE WHEN event_time >= ? THEN 1 ELSE 0 END),
                    COUNT(*),
                    AVG(amount)
                FROM card_history
                WHERE card_key = ? AND event_time >= ? AND event_time < ?
                """,
                (event_time - 3600.0, card_key, event_time - 86400.0, event_time),
            ).fetchone()

            count_1h = int(counts[0] or 0)
            count_24h = int(counts[1] or 0)
            mean_24h = float(counts[2]) if counts[2] is not None else None

            dt = _as_utc_datetime(transaction["timestamp"])
            distance = _haversine_km(
                float(transaction["cardholder_lat"]),
                float(transaction["cardholder_long"]),
                float(transaction["merchant_lat"]),
                float(transaction["merchant_long"]),
            )
            features = {
                "amt": amount,
                "amt_log1p": math.log1p(max(amount, 0.0)),
                "hour_sin": math.sin(2 * math.pi * dt.hour / 24),
                "hour_cos": math.cos(2 * math.pi * dt.hour / 24),
                "weekday_sin": math.sin(2 * math.pi * dt.weekday() / 7),
                "weekday_cos": math.cos(2 * math.pi * dt.weekday() / 7),
                "month": dt.month,
                "is_weekend": int(dt.weekday() >= 5),
                "distance_km": distance,
                "city_pop_log1p": math.log1p(max(int(transaction["city_population"]), 0)),
                "card_txn_count_1h": count_1h,
                "card_txn_count_24h": count_24h,
                "card_amount_mean_24h": mean_24h,
                "amount_to_card_mean_24h": (
                    amount / max(mean_24h, 1e-3) if mean_24h is not None else None
                ),
                "merchant": transaction["merchant"],
                "category": transaction["category"],
                "state": transaction["state"],
            }

            feature_ms = (time.perf_counter() - started) * 1000
            result = scorer(features)

            connection.execute(
                "INSERT INTO card_history(card_key, event_time, amount) VALUES (?, ?, ?)",
                (card_key, event_time, amount),
            )

        result["feature_engineering_ms"] = round(feature_ms, 3)
        result["total_processing_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return result
