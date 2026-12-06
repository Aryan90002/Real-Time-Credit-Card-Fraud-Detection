# Real-Time Credit Card Fraud Detection System

An end-to-end machine-learning prototype for identifying potentially fraudulent card transactions. It includes a reproducible training pipeline, evaluation reports, transaction feature engineering, a FastAPI scoring service, and a Streamlit dashboard.

## Capabilities

- CSV data loading and binary-label validation.
- Stratified train/test evaluation.
- Deterministic transaction feature engineering (including log transforms for common `Amount` and `Time` fields).
- Numeric imputation/scaling and categorical imputation/one-hot encoding.
- SMOTE oversampling inside each base learner's training folds to limit validation leakage.
- A stacked ensemble with XGBoost and Random Forest base learners and Logistic Regression as the meta-learner.
- Precision, recall, F1, ROC-AUC, average precision, false-positive rate, and confusion-matrix reporting.
- Persisted model bundle, single-transaction and batch prediction API endpoints.
- Streamlit interface for manual transaction scoring.

## Reported metrics must be reproduced

Performance depends on the actual dataset, label quality, split strategy, feature columns, threshold, and hardware. This repository does **not** claim that the following resume figures have already been reproduced: 1.2M transactions, 0.991 ROC-AUC, 94.3% recall, 91.7% precision, 46% lower false-positive rate, and sub-50ms scoring. They are validation targets. Train the model on the exact dataset and retain the generated metrics and latency measurements before presenting these figures as achieved results.

## Dataset

The training CSV must contain:
- A binary target column (default: `Class`), where 1 means fraud and 0 means legitimate.
- One or more feature columns representing each transaction.

The well-known anonymized credit-card benchmark uses `V1`...`V28`, `Time`, `Amount`, and `Class`; other data sources may use different feature names. The pipeline supports numeric and categorical columns. Put your local dataset at `data/transactions.csv` or provide another path with `--data`.

Do not commit payment-card numbers, personally identifiable information, or private datasets. Dataset files are excluded from Git by `.gitignore`.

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

## Train and evaluate

1. Put the labeled CSV at `data/transactions.csv`.
2. Train the ensemble:

```bash
python -m src.train --data data/transactions.csv --target Class
```

Optional decision threshold:

```bash
python -m src.train --data data/transactions.csv --target Class --threshold 0.5
```

The script writes the following local files to `artifacts/`:
- `fraud_model.joblib` — fitted preprocessing and stacked model.
- `metrics.json` — held-out evaluation metrics and sample counts.
- `evaluation.png` — confusion matrix and ROC curve.

The test partition is kept separate from preprocessing and model fitting. SMOTE is contained within each base learner pipeline and therefore operates only on the relevant training fold.

## Run the API

```bash
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

### Single transaction

`POST /predict`

```json
{
  "features": {
    "Time": 12000,
    "Amount": 83.5,
    "V1": -1.2,
    "V2": 0.4
  }
}
```

The request must include every feature used during training. The response contains the fraud probability, configured threshold, predicted class, and measured model inference time for that request.

### Batch scoring

`POST /predict/batch` accepts 1–500 transactions in one request. Each transaction must use the same feature schema as the training CSV.

### Health check

`GET /health` indicates whether a trained model artifact is available.

## Run the dashboard

In a second terminal:

```bash
streamlit run dashboard/app.py
```

By default, the dashboard calls `http://127.0.0.1:8000`. Set `FRAUD_API_URL` to point it to another API address.

## Configuration

- `FRAUD_MODEL_PATH`: model artifact path (default: `artifacts/fraud_model.joblib`).
- `FRAUD_API_URL`: API base URL used by Streamlit (default: `http://127.0.0.1:8000`).
- `FRAUD_THRESHOLD`: default decision threshold (default: `0.5`).

## Tests

```bash
pytest -q
```

A GitHub Actions workflow runs the test suite on pushes and pull requests to `main`.

## Project layout

```
api/                    FastAPI scoring service
dashboard/              Streamlit interface
src/
  config.py             Runtime configuration
  data.py               CSV loading and validation
  feature_engineering.py Deterministic transaction features
  preprocessing.py      Imputation, scaling and encoding
  models.py              SMOTE + stacked ensemble definition
  train.py               Training and evaluation entry point
  evaluation.py          Classification metrics and plots
  inference.py           Model loading and transaction scoring
tests/                   Automated tests
data/                    Local dataset (not committed)
artifacts/                Trained models and reports (not committed)
```

## Limitations and responsible use

This is a portfolio/learning prototype, not a production payment authorization system. It implements request-based low-latency scoring, not a Kafka or other message-broker streaming deployment. Inference latency depends on the host machine, model size, request format, and server load; use the API's measured `inference_ms` value to benchmark it.

Fraud detection errors can interrupt legitimate transactions or allow financial loss. Validate the model on representative, time-aware data; monitor drift; protect transaction data; calibrate decision thresholds; and require appropriate human and compliance review before operational use.
