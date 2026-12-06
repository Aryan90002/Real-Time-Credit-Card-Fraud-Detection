import argparse
import json

import numpy as np

from src.data import load_dataset
from src.inference import load_model_bundle, score_transaction


def benchmark(data_path: str, target: str = "is_fraud", limit: int = 500) -> dict:
    if limit < 1:
        raise ValueError("limit must be at least 1")

    X, _ = load_dataset(data_path, target=target)
    bundle = load_model_bundle()
    sample = X.head(limit)
    latencies = [
        score_transaction(row, bundle=bundle)["inference_ms"]
        for row in sample.to_dict(orient="records")
    ]
    values = np.asarray(latencies, dtype=float)
    return {
        "transactions_scored": int(len(values)),
        "mean_inference_ms": round(float(values.mean()), 3),
        "p50_inference_ms": round(float(np.percentile(values, 50)), 3),
        "p95_inference_ms": round(float(np.percentile(values, 95)), 3),
        "max_inference_ms": round(float(values.max()), 3),
        "share_under_50ms_pct": round(float((values < 50).mean() * 100), 2),
        "measurement_scope": "model inference only; excludes HTTP/network overhead",
    }


def main():
    parser = argparse.ArgumentParser(description="Measure per-transaction model inference latency.")
    parser.add_argument("--data", default="data/fraudTest.csv", help="Labeled CSV used to form a feature sample")
    parser.add_argument("--target", default="is_fraud", help="Binary target column")
    parser.add_argument("--limit", type=int, default=500, help="Number of rows to score")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.data, args.target, args.limit), indent=2))


if __name__ == "__main__":
    main()
