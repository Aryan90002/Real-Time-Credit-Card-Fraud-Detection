from pathlib import Path

import numpy as np
import pandas as pd


SPARKOV_REQUIRED_COLUMNS = {
    "trans_date_trans_time", "cc_num", "amt", "merchant", "category",
    "lat", "long", "city_pop", "merch_lat", "merch_long",
}


def _read_frame(path: str | Path, target: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    columns = pd.read_csv(csv_path, nrows=0).columns.tolist()
    if target == "is_fraud" and SPARKOV_REQUIRED_COLUMNS.issubset(columns):
        wanted = SPARKOV_REQUIRED_COLUMNS | {target}
        if "state" in columns:
            wanted.add("state")
        return pd.read_csv(csv_path, usecols=lambda name: name in wanted)
    return pd.read_csv(csv_path)


def _validate_target(frame: pd.DataFrame, target: str) -> pd.Series:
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
    return y.astype(int).reset_index(drop=True)


def _sparkov_features(
    frame: pd.DataFrame, history_frame: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Create transaction features using strictly prior events for each card.

    When history_frame is supplied, its events seed the per-card history used
    for rows in frame. This supports a later, independent test CSV without
    losing the training-period history needed by velocity features.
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

    history_groups = {}
    history_timestamps = None
    if history_frame is not None:
        history_timestamps = pd.to_datetime(
            history_frame["trans_date_trans_time"], errors="coerce"
        )
        if history_timestamps.isna().any():
            raise ValueError("History contains invalid transaction timestamps.")
        history_groups = history_frame.groupby("cc_num", sort=False).indices

    count_1h = np.zeros(len(ordered), dtype=np.float32)
    count_24h = np.zeros(len(ordered), dtype=np.float32)
    mean_24h = np.full(len(ordered), np.nan, dtype=np.float32)
    one_hour_ns = np.int64(pd.Timedelta(hours=1).value)
    one_day_ns = np.int64(pd.Timedelta(hours=24).value)

    for positions in ordered.groupby("cc_num", sort=False).indices.values():
        card = ordered.iloc[int(positions[0])]["cc_num"]
        card_times_current = time_ns[positions]
        card_amounts_current = amount_values[positions]

        history_positions = history_groups.get(card)
        if history_positions is not None and len(history_positions):
            history_rows = history_frame.iloc[history_positions]
            hist_times = history_timestamps.iloc[history_positions].astype("int64").to_numpy()
            hist_amounts = (
                pd.to_numeric(history_rows["amt"], errors="coerce")
                .fillna(0).clip(lower=0).to_numpy(dtype=float)
            )
            merge_order = np.argsort(hist_times, kind="stable")
            hist_times = hist_times[merge_order]
            hist_amounts = hist_amounts[merge_order]
            card_times = np.concatenate((hist_times, card_times_current))
            card_amounts = np.concatenate((hist_amounts, card_amounts_current))
        else:
            card_times = card_times_current
            card_amounts = card_amounts_current

        prefix = np.concatenate(([0.0], np.cumsum(card_amounts, dtype=np.float64)))
        right = np.searchsorted(card_times, card_times_current, side="left")
        left_1h = np.searchsorted(card_times, card_times_current - one_hour_ns, side="left")
        left_24h = np.searchsorted(card_times, card_times_current - one_day_ns, side="left")

        n_1h = right - left_1h
        n_24h = right - left_24h
        count_1h[positions] = n_1h.astype(np.float32)
        count_24h[positions] = n_24h.astype(np.float32)

        totals_24h = prefix[right] - prefix[left_24h]
        valid = n_24h > 0
        card_means = np.full(len(positions), np.nan, dtype=np.float32)
        card_means[valid] = (totals_24h[valid] / n_24h[valid]).astype(np.float32)
        mean_24h[positions] = card_means

    lat1 = np.radians(pd.to_numeric(ordered["lat"], errors="coerce").to_numpy(dtype=float))
    lon1 = np.radians(pd.to_numeric(ordered["long"], errors="coerce").to_numpy(dtype=float))
    lat2 = np.radians(pd.to_numeric(ordered["merch_lat"], errors="coerce").to_numpy(dtype=float))
    lon2 = np.radians(pd.to_numeric(ordered["merch_long"], errors="coerce").to_numpy(dtype=float))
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

    for column in ("merchant", "category", "state"):
        if column in ordered.columns:
            values = ordered[column].astype("object")
            features[column] = values.where(values.notna(), np.nan)

    target = ordered["is_fraud"].astype(int).reset_index(drop=True)
    features = features.reset_index(drop=True)
    features.attrs["temporal_ordered"] = True
    if len(times):
        features.attrs["timestamp_range"] = {
            "start": times.iloc[0].isoformat(),
            "end": times.iloc[-1].isoformat(),
        }
    return features, target


def load_dataset(path: str | Path, target: str = "is_fraud") -> tuple[pd.DataFrame, pd.Series]:
    """Load a labeled CSV, returning engineered features and a binary target."""
    frame = _read_frame(path, target)
    y = _validate_target(frame, target)

    if target == "is_fraud" and SPARKOV_REQUIRED_COLUMNS.issubset(frame.columns):
        return _sparkov_features(frame)

    X = frame.drop(columns=[target])
    if X.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature column.")
    return X, y


def load_chronological_split(
    path: str | Path, target: str = "is_fraud", train_fraction: float = 0.8
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Split a Sparkov CSV by time and build features without future history.

    The training partition is engineered from its own rows. Validation rows
    use the training partition as seed history and then only earlier validation
    events, in timestamp order.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    frame = _read_frame(path, target)
    if target != "is_fraud" or not SPARKOV_REQUIRED_COLUMNS.issubset(frame.columns):
        raise ValueError("Chronological split requires the Sparkov transaction columns.")
    _validate_target(frame, target)

    timestamps = pd.to_datetime(frame["trans_date_trans_time"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Column 'trans_date_trans_time' contains invalid timestamps.")

    order = np.argsort(timestamps.to_numpy(), kind="stable")
    ordered = frame.iloc[order].reset_index(drop=True)
    split_at = int(len(ordered) * train_fraction)
    if split_at < 1 or split_at >= len(ordered):
        raise ValueError("Dataset is too small for the requested chronological split.")

    train_frame = ordered.iloc[:split_at].reset_index(drop=True)
    validation_frame = ordered.iloc[split_at:].reset_index(drop=True)
    X_train, y_train = _sparkov_features(train_frame)
    X_validation, y_validation = _sparkov_features(
        validation_frame, history_frame=train_frame
    )

    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError(
            "Both chronological training and validation partitions must contain both classes."
        )
    return X_train, y_train, X_validation, y_validation


def load_chronological_window(
    path: str | Path,
    train_end_fraction: float,
    calibration_end_fraction: float,
    evaluation_end_fraction: float,
    target: str = "is_fraud",
) -> tuple[
    pd.DataFrame, pd.Series,
    pd.DataFrame, pd.Series,
    pd.DataFrame, pd.Series,
]:
    """Build one expanding train/calibration/evaluation window from Sparkov data.

    Each partition is ordered by transaction time. Training features use only
    earlier training events; calibration features use training plus earlier
    calibration events; evaluation features use training, calibration, and
    earlier evaluation events. Evaluation rows never seed earlier features.
    """
    if not (
        0 < train_end_fraction < calibration_end_fraction < evaluation_end_fraction <= 1
    ):
        raise ValueError(
            "Window fractions must satisfy 0 < train_end < calibration_end "
            "< evaluation_end <= 1."
        )

    frame = _read_frame(path, target)
    if target != "is_fraud" or not SPARKOV_REQUIRED_COLUMNS.issubset(frame.columns):
        raise ValueError("Chronological windows require the Sparkov transaction columns.")
    _validate_target(frame, target)
    timestamps = pd.to_datetime(frame["trans_date_trans_time"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Column 'trans_date_trans_time' contains invalid timestamps.")

    order = np.argsort(timestamps.to_numpy(), kind="stable")
    ordered = frame.iloc[order].reset_index(drop=True)
    n_rows = len(ordered)
    train_end = int(n_rows * train_end_fraction)
    calibration_end = int(n_rows * calibration_end_fraction)
    evaluation_end = int(n_rows * evaluation_end_fraction)
    if train_end < 1 or calibration_end <= train_end or evaluation_end <= calibration_end:
        raise ValueError("Dataset is too small for the requested chronological windows.")

    train_frame = ordered.iloc[:train_end].reset_index(drop=True)
    calibration_frame = ordered.iloc[train_end:calibration_end].reset_index(drop=True)
    evaluation_frame = ordered.iloc[calibration_end:evaluation_end].reset_index(drop=True)

    X_train, y_train = _sparkov_features(train_frame)
    X_calibration, y_calibration = _sparkov_features(
        calibration_frame, history_frame=train_frame
    )
    history_for_evaluation = pd.concat(
        [train_frame, calibration_frame], ignore_index=True
    )
    X_evaluation, y_evaluation = _sparkov_features(
        evaluation_frame, history_frame=history_for_evaluation
    )

    for name, labels in (
        ("Training", y_train),
        ("Calibration", y_calibration),
        ("Evaluation", y_evaluation),
    ):
        if labels.nunique() != 2:
            raise ValueError(f"{name} partition must contain both target classes.")

    return (
        X_train, y_train,
        X_calibration, y_calibration,
        X_evaluation, y_evaluation,
    )


def load_dataset_with_history(
    path: str | Path, history_path: str | Path, target: str = "is_fraud"
) -> tuple[pd.DataFrame, pd.Series]:
    """Load an evaluation CSV and calculate velocity features using prior training rows."""
    history_frame = _read_frame(history_path, target)
    evaluation_frame = _read_frame(path, target)
    if (
        target == "is_fraud"
        and SPARKOV_REQUIRED_COLUMNS.issubset(history_frame.columns)
        and SPARKOV_REQUIRED_COLUMNS.issubset(evaluation_frame.columns)
    ):
        _validate_target(history_frame, target)
        y_raw = _validate_target(evaluation_frame, target)
        history_times = pd.to_datetime(
            history_frame["trans_date_trans_time"], errors="coerce"
        )
        evaluation_times = pd.to_datetime(
            evaluation_frame["trans_date_trans_time"], errors="coerce"
        )
        if history_times.isna().any() or evaluation_times.isna().any():
            raise ValueError("Train/test transaction timestamps must all be valid.")
        if history_times.max() > evaluation_times.min():
            raise ValueError(
                "The external test file must start at or after the final training timestamp "
                "for this chronological history calculation."
            )

        X, y_sorted = _sparkov_features(evaluation_frame, history_frame=history_frame)
        test_order = np.argsort(evaluation_times.to_numpy(), kind="stable")
        return X, y_raw.iloc[test_order].reset_index(drop=True)

    X = evaluation_frame.drop(columns=[target])
    y = _validate_target(evaluation_frame, target)
    return X, y
