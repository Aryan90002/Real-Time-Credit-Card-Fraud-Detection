# Real-Time Credit Card Fraud Detection System

An end-to-end fraud-classification prototype built around transaction-level feature engineering, a stacked XGBoost + Random Forest model, and a FastAPI scoring service with a Streamlit interface.

## Dataset

The default data source is the Sparkov simulated credit-card transaction dataset published by Kaggle user kartik2112:

https://www.kaggle.com/datasets/kartik2112/fraud-detection

The supplied files commonly contain:
- `fraudTrain.csv`: 1,296,675 labeled transactions (about 1.3M).
- `fraudTest.csv`: 555,719 labeled transactions.
- Target: `is_fraud` (1 = fraud, 0 = legitimate).

This is simulated data generated with the Sparkov simulator, not real bank/customer payment records. Treat metrics as benchmark results on simulated data, not evidence of performance at a financial institution.

### Local dataset placement

Extract the download so these files exist locally:

```
data/
  fraudTrain.csv
  fraudTest.csv
```

The repository ignores local data files. Do not commit cardholder data or downloaded CSVs.

## Implemented pipeline

1. Validate the binary `is_fraud` target.
2. Parse timestamps and order transactions chronologically.
3. Create cyclical time-of-day and weekday features.
4. Calculate approximate cardholder-to-merchant distance using the Haversine formula.
5. Calculate strictly prior per-card transaction counts over the previous hour and 24 hours, plus the prior 24-hour mean amount.
6. Use card number only as a temporary grouping key for historical features; remove it and direct personal identifiers from model features.
7. Impute/scale numeric columns and impute/one-hot encode merchant, category and state fields.
8. Train Random Forest and XGBoost base learners with SMOTE inside each training fold.
9. Stack base learner probabilities using Logistic Regression as the meta-learner.
10. Evaluate on the separate later-period `fraudTest.csv`, not on a random slice of training rows.

When building test features, transactions in `fraudTrain.csv` seed each card's history. The test file is then processed chronologically, allowing later test transactions to use only earlier training/test events.

SMOTE targets a 10% minority-to-majority ratio by default rather than forcing an unnecessarily large 1:1 resample. Preprocessing and resampling are fitted inside the training folds.

## Setup

Python 3.10 or 3.11 is recommended.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS/Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train on fraudTrain and evaluate on fraudTest

With both CSV files in the local `data/` folder:

```bash
python -m src.train --data data/fraudTrain.csv --test-data data/fraudTest.csv --target is_fraud
```

The model is fitted on all 1,296,675 training rows and evaluated on the separate 555,719-row later-period test file. This full stacked training run can require substantial RAM and CPU time.

The script writes local files to `artifacts/`:
- `fraud_model.joblib`: fitted preprocessing and stacked ensemble.
- `metrics.json`: ROC-AUC, average precision, precision, recall, F1, false-positive rate, confusion counts, baseline comparisons and sample details.
- `evaluation.png`: confusion matrix and ROC curve.

To run a smaller internal chronological split instead, omit `--test-data`.

## Run the API

```bash
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

- `GET /health`: check whether a trained model is available.
- `POST /transactions/score`: submit a raw transaction. The service derives temporal, distance, and prior per-card history features, scores it, then stores a pseudonymous card-token hash for subsequent events.
- `POST /predict`: score a pre-engineered feature record.
- `POST /predict/batch`: score 1–500 pre-engineered transactions in one request.

### Raw transaction scoring

`POST /transactions/score`

```json
{
  "card_token": "demo-card-001",
  "timestamp": "2020-06-22T10:15:00Z",
  "amount": 125.0,
  "merchant": "fraud_example_merchant",
  "category": "grocery_pos",
  "state": "NY",
  "cardholder_lat": 40.0,
  "cardholder_long": -74.0,
  "merchant_lat": 40.1,
  "merchant_long": -74.1,
  "city_population": 10000
}
```

Use a synthetic token, not a real payment-card number. The SQLite store retains an HMAC hash of that token and transaction time/amount; it does not store the supplied token itself. Set a private `FRAUD_CARD_HASH_SALT` before deployment. Set `FRAUD_TRANSACTION_DB` to change the SQLite database path.

The response includes fraud probability, predicted label, model inference time, feature-engineering time and total local processing time.

## Benchmark inference latency

After training, run:

```bash
python -m src.benchmark --data data/fraudTest.csv --limit 500
```

This reports mean, median, 95th percentile and maximum model inference time, plus the share below 50ms. Measurements exclude HTTP/network overhead and must be measured on the target hardware.

## Run the dashboard

In a second terminal:

```bash
streamlit run dashboard/app.py
```

By default, it calls `http://127.0.0.1:8000`. Set `FRAUD_API_URL` to use a different API address.

## Tests

```bash
pytest -q
```

GitHub Actions runs these tests on pushes and pull requests to `main`.

## Project layout

```
api/                     FastAPI scoring service
dashboard/               Streamlit interface
src/
  config.py              Runtime configuration
  data.py                CSV loading and Sparkov feature generation
  feature_engineering.py Generic Amount/Time transformations
  online_features.py     SQLite-backed online behavioral features
  preprocessing.py       Imputation, scaling and categorical encoding
  models.py               SMOTE + stacked XGBoost/Random Forest
  train.py                Training and independent evaluation
  benchmark.py            Model inference latency benchmark
  evaluation.py           Classification metrics and plots
  inference.py             Model loading and transaction scoring
tests/                    Automated tests
data/                     Local dataset (not committed)
artifacts/                 Model, database and metrics (not committed)
```

## Reported metrics must be reproduced

The resume figures (0.991 ROC-AUC, 94.3% recall, 91.7% precision, 46% lower false-positive rate, and sub-50ms scoring) have not been verified. Results depend on the exact dataset version, engineered features, decision threshold, library versions and hardware. Only state these metrics as achieved after `artifacts/metrics.json` and the latency benchmark reproduce them. The dataset has 1,296,675 training rows (about 1.3M), not exactly 1.2M.

## Responsible use and limitations

This is a portfolio/learning prototype, not a production payment authorization system. The API implements request-based online scoring; it does not contain a Kafka/message-broker consumer or production-grade distributed state. Validate on representative, time-aware data; monitor drift; protect transaction information; calibrate thresholds; and require human/compliance review before operational use.
