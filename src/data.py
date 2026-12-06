from pathlib import Path

import numpy as np
import pandas as pd


SPARKOV_REQUIRED_COLUMNS = {
    "trans_date_trans_time", "cc_num", "amt", "merchant", "category",
    "lat", "long", "city_pop", "merch_lat", "merch_long",
}


def _sparkov_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Create transaction-only features from the Sparkov fraud-detection CSV.

    Card-number identifiers are used only to build strictly historical
    per-card velocity features and are removed from the returned feature set.
    Names, addresses, birth dates, and other direct identifiers are never used.
    """
    missing = SPARKOV_REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Sparkov dataset is missing required columns: {sorted(missing)}")
    if "is_fraud" not in frame.columns:
        raise ValueError("Sparkov dataset must contain the 'is_fraud' target column.")

    timestamps = pd.to_datetime(frame["trans_date_trans_time"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Column 'trans_date_trans_time' contains invalid timestamps.")

    order = np.argsort(timestamps.to_numpy(), kind="stable")
    ordered = frame.iloc[order].reset_index(drop=True)
    times = timestamps.iloc[order].reset_index(drop=True)
    amounts = pd.to_numeric(ordered["amt"], errors="coerce").fillna(0).clip(lower=0)
    amount_values = amounts.to_numpy(dtype=float)
    time_ns = times.astype("int64").to_numpy()

    # Historical, card-specific activity features. searchsorted(..., side='left')
    # excludes all transactions at the current timestamp, preventing same-time
    # transactions from using one another as history.
    count_1h = np.zeros(len(ordered), dtype=np.float32)
    count_24h = np.zeros(len(ordered), dtype=np.float32)
    mean_24h = np.full(len(ordered), np.nan, dtype=np.float32)
    prefix_windows = {
        "1h": np.int64(pd.Timedelta(hours=1).value),
        "24h": np.int64(pd.Timedelta(hours=24).value),
    }

    for positions in ordered.groupby("cc_num", sort=False).indices.values():
        card_times = time_ns[positions]
        card_amounts = amount_values[positions]
        prefix = np.concatenate(([0.0], np.cumsum(card_amounts, dtype=np.float64)))
        right = np.searchsorted(card_times, card_times, side="left")

        left_1h = np.searchsorted(card_times, card_times - prefix_windows["1h"], side="left")
        left_24h = np.searchsorted(card_times, card_times - prefix_windows["24h"], side="left")

        n_1h = right - left_1h
        n_24h = right - left_24h
        count_1h[positions] = n_1h.astype(np.float32)
        count_24h[positions] = n_24h.astype(np.float32)

        totals_24h = prefix[right] - prefix[left_24h]
        valid = n_24h > 0
        card_means = np.full(len(positions), np.nan, dtype=np.float32)
        card_means[valid] = (totals_24h[valid] / n_24h[valid]).astype(np.float32)
        mean_24h[positions] = card_means

    radians = np.radians
    lat1 = radians(pd.to_numeric(ordered["lat"], errors="coerce").to_numpy(dtype=float))
    lon1 = radians(pd.to_numeric(ordered["long"], errors="coerce").to_numpy(dtype=float))
    lat2 = radians(pd.to_numeric(ordered["merch_lat"], errors="coerce").to_numpy(dtype=float))
    lon2 = radians(pd.to_numeric(ordered["merch_long"], errors="coerce").to_numpy(dtype=float))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = np.sin(delta_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    distance_km = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))

    hour = times.dt.hour.to_numpy()
    weekday = times.dt.dayofweek.to_numpy()
    month = times.dt.month.to_numpy()
    city_pop = pd.to_numeric(ordered["city_pop"], errors="coerce")

    features = pd.DataFrame({
        "amt": amount_values,
        "amt_log1p": np.log1p(amount_values),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "month": month.astype(np.int8),
        "is_weekend": (weekday >= 5).astype(np.int8),
        "distance_km": distance_km,
        "city_pop_log1p": np.log1p(city_pop.clip(lower=0)),
        "card_txn_count_1h": count_1h,
        "card_txn_count_24h": count_24h,
        "card_amount_mean_24h": mean_24h,
        "amount_to_card_mean_24h": amount_values / np.maximum(mean_24h, 1e-3),
    })

    # Keep useful merchant context; remove cardholder and transaction identifiers.
    for column in ("merchant", "category", "state"):
        if column in ordered.columns:
            values = ordered[column].astype("object")
            features[column] = values.where(values.notna(), np.nan)

    target = ordered["is_fraud"].astype(int).reset_index(drop=True)
    features = features.reset_index(drop=True)
    features.attrs["temporal_ordered"] = True
    return features, target


def load_dataset(path: str | Path, target: str = "is_fraud") -> tuple[pd.DataFrame, pd.Series]:
    """Load a labeled CSV, returning features and a binary fraud target.

    Recognizes the Sparkov/Kaggle schema and builds chronological behavioral
    features. Other datasets use a generic tabular loading path.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}. Download a labeled dataset and pass its path with --data."
        )

    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if target not in frame.columns:
        raise ValueError(
            f"Target column '{target}' was not found. Available columns: {list(frame.columns)}"
        )

    y = frame[target]
    if y.isna().any():
        raise ValueError(f"Target column '{target}' contains missing values.")
    labels = set(pd.Series(y).unique().tolist())
    if not labels.issubset({0, 1, False, True}):
        raise ValueError(f"Target must be binary 0/1; found labels: {sorted(labels)}")

    if target == "is_fraud" and SPARKOV_REQUIRED_COLUMNS.issubset(frame.columns):
        return _sparkov_features(frame)

    X = frame.drop(columns=[target])
    if X.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature column.")
    return X, y.astype(int).reset_index(drop=True)
