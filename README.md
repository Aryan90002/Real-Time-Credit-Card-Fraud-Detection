# Real-Time Credit Card Fraud Detection System

A reproducible machine-learning application for identifying potentially fraudulent card transactions. The repository contains a training pipeline, model evaluation, a FastAPI scoring service, and a Streamlit dashboard.

## What is implemented

- Tabular data loading and validation for a labeled binary fraud dataset.
- Stratified train/test evaluation.
- Preprocessing for numeric and categorical columns.
- Training-fold-only SMOTE to reduce class imbalance without leaking synthetic examples into validation data.
- Random Forest and XGBoost models combined with soft voting.
- Precision, recall, F1, ROC-AUC, average precision, confusion matrix, and false-positive-rate reporting.
- Persisted model bundle and prediction API.
- Streamlit interface for scoring a transaction and viewing model information.

## Important note about reported metrics

The model performance depends on the exact dataset, feature definitions, split strategy, and environment. No performance numbers are claimed by this repository until you train and evaluate it on your dataset. The resume figures (1.2M transactions, 0.991 ROC-AUC, 94.3% recall, 91.7% precision, 46% lower false-positive rate, and sub-50ms scoring) are targets to validate, not preloaded or guaranteed results.

## Dataset

This project expects a CSV file with:
- A binary target column identifying fraud (default: `Class`, with 1 = fraud and 0 = legitimate).
- Transaction feature columns. Identifier-only columns can be excluded using configuration.
- Optional numeric/categorical fields. The provided public credit-card benchmark dataset commonly uses anonymized numeric `V1`...`V28`, `Time`, and `Amount` features with `Class` as the target.

Download your dataset from a legitimate source and place it at `data/transactions.csv`. Do not commit sensitive payment-card data or personally identifiable information. The dataset is intentionally not included in this repository.

## Quick start

### 1. Create an environment

Python 3.10 or 3.11 is recommended.

Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Add dataset

Place the CSV at `data/transactions.csv`, or supply another path with `--data`.

### 3. Train and evaluate

```bash
python -m src.train --data data/transactions.csv --target Class
```

Outputs are written to `artifacts/`:
- `fraud_model.joblib` — fitted preprocessing + ensemble pipeline.
- `metrics.json` — held-out evaluation metrics.
- `evaluation.png` — confusion matrix and ROC curve.

### 4. Start the API

```bash
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs to test the prediction endpoint.

### 5. Start the dashboard

In another terminal:
```bash
streamlit run dashboard/app.py
```

The dashboard connects to the API at `http://127.0.0.1:8000`. Set `FRAUD_API_URL` to use another address.

## API

`POST /predict`

Example request body (field names must match the features used for training):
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

The actual required fields are determined by your training CSV. The endpoint returns a fraud probability and a threshold-based label.

## Configuration

Environment variables:
- `FRAUD_MODEL_PATH`: model path (default `artifacts/fraud_model.joblib`).
- `FRAUD_API_URL`: API base URL for Streamlit (default `http://127.0.0.1:8000`).

## Tests

```bash
pytest
```

## Project structure

```
api/                 FastAPI application
dashboard/           Streamlit user interface
src/                 Data loading, training, evaluation and inference
tests/               Automated tests
data/                Local dataset (not committed)
artifacts/           Trained model and evaluation outputs (not committed)
requirements.txt
```

## Responsible use

This is an educational decision-support prototype, not a production payment authorization system. Fraud labels are highly imbalanced and a false positive can disrupt a legitimate customer transaction. Review thresholds with domain experts, monitor drift, protect transaction data, and require human governance before operational use.
