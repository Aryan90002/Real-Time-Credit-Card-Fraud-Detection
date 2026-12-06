from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "fraudTrain.csv"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = Path(os.getenv("FRAUD_MODEL_PATH", ARTIFACT_DIR / "fraud_model.joblib"))
TRANSACTION_DB_PATH = Path(
    os.getenv("FRAUD_TRANSACTION_DB", ARTIFACT_DIR / "transaction_history.db")
)
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
RANDOM_STATE = 42
DEFAULT_THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
