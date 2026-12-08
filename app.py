"""Fraud detection dashboard. Run: streamlit run app.py"""
import datetime as dt

import pandas as pd
import streamlit as st

from train import CATEGORIES, COUNTRIES, TYPES, explain, features, train

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️")
st.title("🛡️ FraudDetection")
st.caption("Fraud risk scoring demo, trained on synthetic data")


@st.cache_resource(show_spinner="Training the model...")
def load_model():
    return train()


bundle = load_model()
metrics = bundle["metrics"]

a, b, c = st.columns(3)
a.metric("Fraud recall", f"{metrics['recall']:.1%}")
b.metric("False positive rate", f"{metrics['false_positive_rate']:.2%}")
c.metric("Precision", f"{metrics['precision']:.1%}")
st.write(f"Model: **{bundle['name']}**")

st.subheader("Check a transaction")
with st.form("transaction"):
    amount = st.number_input("Amount", min_value=0.01, value=950.0)
    hour = st.slider("Hour of day", 0, 23, 2)
    tx_type = st.selectbox("Transaction type", TYPES, index=1)
    category = st.selectbox("Merchant category", CATEGORIES, index=5)
    country = st.selectbox("Country", COUNTRIES, index=5)
    device = st.slider("Device risk score", 0.0, 1.0, 0.75)
    ip = st.slider("IP risk score", 0.0, 1.0, 0.70)
    submitted = st.form_submit_button("Check")

if submitted:
    X = features(pd.DataFrame([{
        "timestamp": dt.datetime(2026, 1, 1, hour), "amount": amount,
        "transaction_type": tx_type, "merchant_category": category, "country": country,
        "device_risk_score": device, "ip_risk_score": ip,
    }]))
    probability = float(bundle["pipeline"].predict_proba(X)[0, 1])

    st.metric("Risk score", f"{probability * 100:.0f} / 100")
    if probability >= bundle["threshold"]:
        st.error("Suspicious: send for review")
    else:
        st.success("Approved")
    st.caption(f"Review threshold: {bundle['threshold'] * 100:.0f} / 100")

    effects, method = explain(bundle, X)
    st.subheader("Why?")
    st.caption(f"{method}. Positive raises risk, negative lowers it.")
    st.bar_chart(effects)
      
