import os
import requests
import streamlit as st

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="centered")
st.title("🛡️ Credit Card Fraud Detection")
st.caption("Transaction scoring powered by your locally trained ensemble.")

api_url = os.getenv("FRAUD_API_URL", "http://127.0.0.1:8000").rstrip("/")
st.info("Start the API in another terminal with: uvicorn api.main:app --reload")

try:
    health = requests.get(f"{api_url}/health", timeout=3)
    if health.ok and health.json().get("status") == "ready":
        st.success(f"Model ready · {health.json()['feature_count']} input features")
    else:
        st.warning("Model is not trained yet. Add a dataset and run the training command in README.md.")
except requests.RequestException:
    st.warning("API is not reachable. Start FastAPI and refresh this page.")

st.subheader("Score a transaction")
st.write("Enter feature names and numeric values matching the columns used during training.")
with st.form("transaction_form"):
    raw = st.text_area(
        "Transaction features (JSON)",
        value='{"Amount": 100.0}',
        height=160,
        help="Supply every feature expected by the trained model. This example is only a placeholder.",
    )
    submitted = st.form_submit_button("Check transaction")

if submitted:
    import json
    try:
        features = json.loads(raw)
        if not isinstance(features, dict):
            raise ValueError("JSON must be an object mapping feature names to values.")
        response = requests.post(f"{api_url}/predict", json={"features": features}, timeout=10)
        if response.ok:
            result = response.json()
            st.metric("Fraud probability", f"{result['fraud_probability']:.2%}")
            if result["prediction"] == "fraud":
                st.error("Flagged as potentially fraudulent")
            else:
                st.success("Classified as likely legitimate")
            st.caption(f"Decision threshold: {result['threshold']:.2f}")
        else:
            st.error(response.json().get("detail", response.text))
    except json.JSONDecodeError:
        st.error("Enter valid JSON.")
    except requests.RequestException as exc:
        st.error(f"Could not contact prediction API: {exc}")
    except ValueError as exc:
        st.error(str(exc))
