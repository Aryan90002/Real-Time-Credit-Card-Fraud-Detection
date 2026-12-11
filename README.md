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
10. Split `fraudTrain.csv` chronologically: first 80% for model fitting and final 20% for threshold validation.
11. Select each model's threshold on validation data by maximizing precision while maintaining at least 95% recall.
12. Evaluate the selected thresholds once on the separate later-period `fraudTest.csv`.

For validation features, only the first 80% training period seeds card history; validation transactions are processed chronologically, so each row uses only earlier training/validation events. For final test features, the full earlier `fraudTrain.csv` period seeds history, and test rows are processed chronologically. No future transaction contributes to a historical feature.

SMOTE targets a 10% minority-to-majority ratio by default rather than forcing an unnecessarily large 1:1 resample. Preprocessing and resampling are fitted within training folds only. Thresholds are never selected using `fraudTest.csv`.

## Setup

Python 3.10 or 3.11 is supported; the verified local environment uses Python 3.11.9. Dependencies, including pytest and httpx, are listed in `requirements.txt`.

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

The model is fitted on the first 80% of chronologically ordered `fraudTrain.csv`. The final 20% selects thresholds that maximize precision subject to at least 95% recall. The resulting ensemble and Random Forest baseline thresholds are then evaluated once on the separate later-period `fraudTest.csv`. This full stacked training run can require substantial RAM and CPU time.

Use `--minimum-recall` to set a different validation recall floor. Do not select this value or a threshold by looking at `fraudTest.csv` results.

The script writes local files to `artifacts/`:
- `fraud_model.joblib`: fitted preprocessing and stacked ensemble.
- `metrics.json`: selected thresholds, validation and test metrics for the ensemble and Random Forest baseline, confusion matrices, ROC-AUC, precision, recall, F1 and false-positive rates.
- `evaluation.png`: test confusion matrices at the validation-selected thresholds and ROC curves for both models.

`fraudTest.csv` is used only after threshold selection for final evaluation.

### Saved evaluation results

The following values are read from the currently saved `artifacts/metrics.json`. Thresholds were selected on the final chronological 20% of `fraudTrain.csv`; `fraudTest.csv` was evaluated once and was not used for threshold selection.

| Model | Threshold | Validation precision | Validation recall | Validation F1 | Test precision | Test recall | Test F1 | Test ROC-AUC | Test average precision | Test TP / TN / FP / FN | Test FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost + Random Forest stack | 0.9722275337964844 | 0.685741 | 0.950585 | 0.796730 | 0.627076 | 0.932867 | 0.750000 | 0.994893 | 0.911545 | 2001 / 552384 / 1190 / 144 | 0.002150 |
| Random Forest | 0.37102870364551876 | 0.732098 | 0.950585 | 0.827157 | 0.669685 | 0.931002 | 0.779013 | 0.995016 | 0.925366 | 1997 / 552589 / 985 / 148 | 0.001779 |

Both models met the 95% recall floor on validation, but neither reached 95% recall on the untouched test set. Test recall was 93.2867% for the stack and 93.1002% for Random Forest. These are results on the stated simulated dataset; they do not establish production performance.

### Rolling chronological Random Forest validation

To compare the existing ordinal `month` feature with cyclical month encoding using `fraudTrain.csv` only:

```bash
python -m src.rolling_validation --data data/fraudTrain.csv
```

This runs three expanding train/calibration/evaluation windows and fits six Random Forest models (three windows for each month encoding). Each threshold is selected from its calibration period to maximize precision while maintaining at least 95% recall, then evaluated on the immediately following unseen period. Preprocessing, SMOTE and per-card history remain confined to training or strictly prior transactions. The command creates a new timestamped `artifacts/rolling_validation_*` directory containing `metrics.json` and `metrics.csv`; it does not use `fraudTest.csv` or overwrite the primary model and metrics artifacts. The six fits can require substantial CPU time and RAM.

## Run the API

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation. The API loads `artifacts/fraud_model.joblib` on demand; `/health` reports `ready` only when the saved bundle can be loaded. It uses the threshold stored in that bundle.

- `GET /health`: check whether a trained model is available.
- `POST /transactions/score`: submit a raw transaction. The service derives temporal, distance, and prior per-card history features, scores it, then stores a pseudonymous card-token hash for subsequent events.
- `POST /predict`: score a pre-engineered feature record.
- `POST /predict/batch`: score 1–500 pre-engineered transactions in one vectorized model call.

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

After training, run the local model benchmark:

```bash
python -m src.benchmark --data data/fraudTest.csv --limit 500
```

This reports mean, median, 95th percentile and maximum model inference time, plus the share below 50ms. It excludes HTTP/network overhead. The following live HTTP benchmark used synthetic pre-engineered records, warmed the endpoint, then sent 10 requests per batch size. Throughput is total records divided by total wall-clock time for the 10 requests (including HTTP client overhead):

| Batch size | Total records / elapsed | Mean latency | Median | p95 | Maximum | Throughput |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 / 2.629 s | 262.89 ms | 264.41 ms | 275.34 ms | 275.34 ms | 3.80 records/s |
| 10 | 100 / 2.779 s | 277.87 ms | 274.24 ms | 331.73 ms | 331.73 ms | 35.99 records/s |
| 100 | 1,000 / 2.838 s | 283.82 ms | 282.73 ms | 314.02 ms | 314.02 ms | 352.33 records/s |

Measurements are from one local run; hardware details were not captured, so they are not portable performance claims. A single `/predict` request also returned HTTP 200 during the smoke check; its one-off response time is not presented as a latency benchmark.

## Run the dashboard

In a second terminal:

```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

By default, it calls `http://127.0.0.1:8000`. Set `FRAUD_API_URL` to use a different API address.

## Tests

```bash
pytest -q
```

GitHub Actions runs these tests on pushes and pull requests to `main`.

Latest verified local run: **23 tests passed** (one Starlette/httpx deprecation warning). The live FastAPI health and prediction endpoints returned successfully. The Streamlit page returned HTTP 200 at `http://127.0.0.1:8501` and is configured to call the local API. These are local smoke checks, not a deployment guarantee.

## Architecture

```mermaid
flowchart LR
    CSV[Sparkov CSVs] --> SPLIT[Chronological train / validation / later test]
    SPLIT --> FE[Partition-aware temporal, distance and prior-card features]
    FE --> PREP[Training-fold preprocessing and SMOTE]
    PREP --> STACK[Random Forest + XGBoost stack]
    STACK --> CAL[Validation threshold selection<br/>precision max, recall >= 95%]
    CAL --> EVAL[One-time later test evaluation]
    STACK --> MODEL[Model artifact + saved threshold]
    CAL --> MODEL
    MODEL --> API[FastAPI scoring API]
    DASH[Streamlit dashboard] --> API
    RAW[Raw transaction request] --> HIST[Prior-only features + SQLite HMAC history]
    HIST --> API
```

The batch API sends all supplied feature rows through one vectorized `predict_proba` call. The dashboard calls the API; it does not load or train the model itself.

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
  rolling_validation.py   Expanding-window RF/month-encoding comparison
  benchmark.py            Model inference latency benchmark
  evaluation.py           Classification metrics and plots
  inference.py             Model loading and transaction scoring
tests/                    Automated tests
data/                     Local dataset (not committed)
artifacts/                 Model, database and metrics (not committed)
```

## Interpretation and limits

The saved test results above are below the validation recall target of 95%; the validation target is not a guarantee of future recall. Results depend on the dataset version, engineered features, threshold, library versions and hardware. The dataset has 1,296,675 training rows (about 1.3M), not exactly 1.2M.

## Responsible use and limitations

This is a portfolio/learning prototype, not a production payment authorization system. The API implements request-based online scoring; it does not contain a Kafka/message-broker consumer or production-grade distributed state. Validate on representative, time-aware data; monitor drift; protect transaction information; calibrate thresholds; and require human/compliance review before operational use.

## Deploy the dashboard and API separately

The Streamlit dashboard and FastAPI service are separate processes. Deploying only
`dashboard/app.py` will not provide predictions: the dashboard must reach a running
API, and the API must be able to read the trained model bundle.

### 1. Prepare the trained model artifact

After training locally, confirm this file exists:

```
artifacts/fraud_model.joblib
```

The model and dataset are intentionally excluded from Git by `.gitignore`.
Do not commit the model or transaction datasets to a public repository. Store the
model in private artifact/object storage or transfer it securely to the API host.
Place it on the API host and set:

```
FRAUD_MODEL_PATH=/absolute/path/to/fraud_model.joblib
```

The API's `/health` endpoint must return `{"status":"ready", ...}` before the
dashboard is connected. A deployment without this file will start without a usable
model and return `model_not_trained` from `/health`.

### 2. Deploy the FastAPI backend

Deploy the repository's root `Dockerfile` to a container host that supports persistent
storage. Configure the service to listen on the host-provided port (the included
Dockerfile currently listens on port 8000). Configure these environment variables:

- `FRAUD_MODEL_PATH`: absolute path to the securely transferred model bundle.
- `FRAUD_TRANSACTION_DB`: path on persistent storage, for example
  `/var/data/transaction_history.db`.
- `FRAUD_CARD_HASH_SALT`: a long, random, private value. Do not use the development
  default in a public deployment.

Set the health-check path to `/health`. Keep the model file and SQLite database on
persistent storage if the host's container filesystem is ephemeral. Verify
`https://YOUR-API-HOST/health` reports `ready`, then open
`https://YOUR-API-HOST/docs` and test a prediction.

### 3. Deploy the Streamlit dashboard

On Streamlit Community Cloud, create an app from this GitHub repository and set the
main file path to `dashboard/app.py`. In the app's **Settings → Secrets**, add:

```toml
FRAUD_API_URL = "https://YOUR-API-HOST"
```

The dashboard reads `FRAUD_API_URL` from Streamlit secrets (or from an environment
variable). For local development it falls back to `http://127.0.0.1:8000`.
After deployment, the green model-ready message should appear only when the remote
API health check confirms that the model is loaded.

### 4. Deployment smoke checks

1. Open the API's `/health`; confirm `status` is `ready`.
2. Open the API's `/docs`; submit a valid request to `POST /predict`.
3. Open the public Streamlit URL; confirm it reports the remote API as ready.
4. Submit a synthetic transaction and confirm a probability and classification appear.
5. Restart the API service and confirm the model still loads and the SQLite history
   remains available.

Do not use real card numbers or real customer transaction data in this demo. This is
a portfolio prototype, not a production payment decision system.
