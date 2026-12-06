from pathlib import Path
import pandas as pd


def load_dataset(path: str | Path, target: str = "Class") -> tuple[pd.DataFrame, pd.Series]:
    """Load a labeled CSV and return features and a binary target."""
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

    X = frame.drop(columns=[target])
    if X.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature column.")
    return X, y.astype(int)
