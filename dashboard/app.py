import json
import os
from datetime import datetime, timezone

import requests
import streamlit as st

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="centered")
st.title("🛡️ Credit Card Fraud Detection")
st.caption("Transaction scoring powered by your locally trained stacked ensemble.")

# Streamlit Community Cloud reads deployment settings from st.secrets;
# local development can continue using the environment variable or localhost.
try:
    secret_api_url = st.secrets.get("FRAUD_API_URL")
except Exception:
    secret_api_url = None

api_url = (
    os.getenv("FRAUD_API_URL")
    or secret_api_url
    or "http://127.0.0.1:8000"
).rstrip("/")

if api_url.startswith(("http://127.0.0.1", "http://localhost")):
    st.info("Local mode: start FastAPI in another terminal with: uvicorn api.main:app --reload")
else:
    st.caption("Connected to the configured remote fraud-scoring API.")

try:
    health = requests.get(f"{api_url}/health", timeout=3)
    if health.ok and health.json().get("status") == "ready":
        st.success(f"Model ready · {health.json()['feature_count']} input features")
    else:
        st.warning("Model is not trained yet. Download the dataset and run the training command in README.md.")
except requests.RequestException:
    st.warning("API is not reachable. Start FastAPI and refresh this page.")

online_tab, feature_tab = st.tabs(["Incoming transaction", "Pre-engineered features"])

with online_tab:
    st.subheader("Score a new transaction")
    st.write(
        "Use a demo card token. Submit another transaction with the same token and a later timestamp "
        "to exercise the SQLite-backed 1-hour and 24-hour history features."
    )
    raw_transaction = {
        "card_token": "demo-card-001",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "amount": 125.0,
        "merchant": "fraud_example_merchant",
        "category": "grocery_pos",
        "state": "NY",
        "cardholder_lat": 40.0,
        "cardholder_long": -74.0,
        "merchant_lat": 40.1,
        "merchant_long": -74.1,
        "city_population": 10000,
    }
    # Initialize the sample only once; keep user edits across Streamlit reruns.
    if "raw_transaction_json" not in st.session_state:
        st.session_state.raw_transaction_json = json.dumps(raw_transaction, indent=2)

    with st.form("raw_transaction_form"):
        raw = st.text_area(
            "Raw transaction (JSON)",
            key="raw_transaction_json",
            height=320,
        )
        raw_submitted = st.form_submit_button("Score incoming transaction")

    if raw_submitted:
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("JSON must be an object.")
            response = requests.post(
                f"{api_url}/transactions/score", json=payload, timeout=15
            )
            if response.ok:
                result = response.json()
                st.metric("Fraud probability", f"{result['fraud_probability']:.2%}")
                if result["prediction"] == "fraud":
                    st.error("Flagged as potentially fraudulent")
                else:
                    st.success("Classified as likely legitimate")
                st.caption(
                    f"Feature engineering: {result['feature_engineering_ms']:.3f} ms · "
                    f"Model inference: {result['inference_ms']:.3f} ms · "
                    f"Total local processing: {result['total_processing_ms']:.3f} ms"
                )
            else:
                st.error(response.json().get("detail", response.text))
        except json.JSONDecodeError:
            st.error("Enter valid JSON.")
        except requests.RequestException as exc:
            st.error(f"Could not contact prediction API: {exc}")
        except ValueError as exc:
            st.error(str(exc))

with feature_tab:
    st.subheader("Score pre-engineered features")
    st.write("Use this route when another system has already generated the model feature columns.")
    sample_features = {
        "amt": 125.0,
        "amt_log1p": 4.8363,
        "hour_sin": 0.0,
        "hour_cos": 1.0,
        "weekday_sin": 0.0,
        "weekday_cos": 1.0,
        "month": 6,
        "is_weekend": 0,
        "distance_km": 7.5,
        "city_pop_log1p": 9.21,
        "card_txn_count_1h": 1,
        "card_txn_count_24h": 3,
        "card_amount_mean_24h": 52.5,
        "amount_to_card_mean_24h": 2.38,
        "merchant": "fraud_example_merchant",
        "category": "grocery_pos",
        "state": "NY",
    }
    if "raw_features_json" not in st.session_state:
        st.session_state.raw_features_json = json.dumps(sample_features, indent=2)

    with st.form("feature_transaction_form"):
        raw_features = st.text_area(
            "Feature payload (JSON)",
            key="raw_features_json",
            height=360,
        )
        feature_submitted = st.form_submit_button("Check feature payload")

    if feature_submitted:
        try:
            features = json.loads(raw_features)
            if not isinstance(features, dict):
                raise ValueError("JSON must be an object mapping feature names to values.")
            response = requests.post(
                f"{api_url}/predict", json={"features": features}, timeout=10
            )
            if response.ok:
                result = response.json()
                st.metric("Fraud probability", f"{result['fraud_probability']:.2%}")
                if result["prediction"] == "fraud":
                    st.error("Flagged as potentially fraudulent")
                else:
                    st.success("Classified as likely legitimate")
                st.caption(
                    f"Decision threshold: {result['threshold']:.2f} · "
                    f"Model inference: {result['inference_ms']:.3f} ms"
                )
            else:
                st.error(response.json().get("detail", response.text))
        except json.JSONDecodeError:
            st.error("Enter valid JSON.")
        except requests.RequestException as exc:
            st.error(f"Could not contact prediction API: {exc}")
        except ValueError as exc:
            st.error(str(exc))
