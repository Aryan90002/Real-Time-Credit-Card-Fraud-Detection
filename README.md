# Real-Time Credit Card Fraud Detection System

An end-to-end fraud-classification prototype built around transaction-level feature engineering, a stacked XGBoost + Random Forest model, and a FastAPI scoring service with a Streamlit interface.

## Dataset used

The default dataset is the Sparkov simulated credit-card transactions dataset published on Kaggle by `kartik2112`:

https://www.kaggle.com/datasets/kartik2112/fraud-detection

The commonly distributed files contain:
- `fraudTrain.csv`: 1,296,675 labeled transactions (about 1.3M).
- `fraudTest.csv`: 555,719 labeled transactions.
- Target: `is_fraud` (1 = fraud, 0 = legitimate).

This is synthetic transaction data generated with the Sparkov simulator, not real bank/customer payment records. Treat results as benchmark results on simulated data, not evidence of performance at a real financial institution.

### Download the dataset

Download the archive from the Kaggle page above and extract `fraudTrain.csv` into this repository's `data/` folder.

You can also use the Kaggle CLI (after installing it and configuring your Kaggle API credentials):

```bash
pip install kaggle
kaggle datasets download -d kartik2112/fraud-detection -p data --unzip
```

The repository ignores local data files; never commit cardholder data or downloaded CSVs.

## Implemented pipeline

1. Load and validate the binary `is_fraud` target.
2. Parse transaction timestamps and order records chronologically.
3. Create time-of-day and weekday cyclical features.
4. Calculate approximate merchant-to-cardholder distance with the Haversine formula.
5. Calculate prior per-card transaction counts over the previous hour and 24 hours, plus the prior 24-hour mean amount. Current-timestamp transactions are excluded from the history window.
6. Use card number only as a temporary grouping key for historical features; remove it and direct personal identifiers from the model features.
7. Impute and scale numeric columns; impute and one-hot encode merchant/category/state fields.
8. Train Random Forest and XGBoost base learners with SMOTE inside each learner's training folds.
9. Combine base-learner probabilities with a Logistic Regression stacking meta-learner.
10. Evaluate on a chronological 80/20 holdout from `fraudTrain.csv`.

SMOTE targets a 10% minority-to-majority ratio by default rather than forcing an unnecessarily large 1:1 resample. All preprocessing and resampling are fitted inside the training folds.

## Reported metrics must be reproduced

The resume figures (0.991 ROC-AUC, 94.3% recall, 91.7% precision, 46% lower false-positive rate, and sub-50ms scoring) have **not** been verified yet. Results depend on the exact data version, feature generation, chronological split, decision threshold, package versions, and hardware. The training script writes measured metrics to `artifacts/metrics.json`; the inference endpoint reports measured model inference time. Only use a metric on your resume after the saved output reproduces it. The benchmark source contains approximately 1.3M training rows, so describe it as 1.29M or 1.3M rather than asserting exactly 1.2M.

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

With `fraudTrain.csv` at `data/fraudTrain.csv`:

```bash
python -m src.train
```

For another CSV, supply its path and target column:

```bash
python -m src.train --data path/to/transactions.csv --target Class
```

The default training run uses an 80/20 chronological split. The holdout represents later transactions, and per-card velocity features use only prior transactions. Outputs are written locally to `artifacts/`:

- `fraud_model.joblib`: fitted preprocessing and stacked ensemble.
- `metrics.json`: ROC-AUC, average precision, precision, recall, F1, false-positive rate, confusion counts, and sample details.
- `evaluation.png`: confusion matrix and ROC curve.

## Run the API

```bash
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

- `GET /health`: check whether a trained model is available.
- `POST /predict`: score one transaction.
- `POST /predict/batch`: score 1–500 transactions in one request.

For the Sparkov dataset, the input feature fields are `amt`, `amt_log1p`, `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`, `month`, `is_weekend`, `distance_km`, `city_pop_log1p`, `card_txn_count_1h`, `card_txn_count_24h`, `card_amount_mean_24h`, `amount_to_card_mean_24h`, `merchant`, `category`, and `state`. The endpoint requires all feature names used during training.

The API returns the fraud probability, threshold-based label, and measured model inference time in milliseconds. This is request-based online scoring; a Kafka/message-broker consumer is not included.

## Run the dashboard

Start the Streamlit interface in a second terminal:

```bash
streamlit run dashboard/app.py
```

By default it calls `http://127.0.0.1:8000`. Set `FRAUD_API_URL` to use a different API base URL.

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
  preprocessing.py       Imputation, scaling and categorical encoding
  models.py               SMOTE + stacked XGBoost/Random Forest
  train.py                Training and chronological evaluation
  evaluation.py           Classification metrics and plots
  inference.py             Model loading and transaction scoring
tests/                    Automated tests
data/                     Local dataset (not committed)
artifacts/                 Trained model and metrics (not committed)
```

## Responsible use and limitations

This is a portfolio/learning prototype, not a production payment authorization system. Validate it on representative, time-aware data; monitor drift; protect transaction information; calibrate thresholds; and require human/compliance review before operational use. False positives can interrupt legitimate payments, while false negatives can allow fraud.
