"""Minimal local UI for the trained churn model."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import model, predict_churn
from app.schemas import CustomerInput

st.set_page_config(page_title="Churn prototype", layout="centered")
st.title("Customer churn prototype")
st.caption("Research demonstration. Scores are estimates, not retention decisions.")

if model is None:
    st.error("Model artifacts missing. Run python -m ml.train from the repository root.")
    st.stop()

with st.form("customer"):
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", [0, 1])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone service", ["Yes", "No"])
    multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
    backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
    protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
    support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
    tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                             "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly charges", min_value=0.0, value=70.35)
    total = st.number_input("Total charges", min_value=0.0, value=844.2)
    submitted = st.form_submit_button("Predict")

if submitted:
    customer = CustomerInput(
        gender=gender, senior_citizen=senior, partner=partner, dependents=dependents,
        tenure=tenure, phone_service=phone, multiple_lines=multiple,
        internet_service=internet, online_security=security, online_backup=backup,
        device_protection=protection, tech_support=support, streaming_tv=tv,
        streaming_movies=movies, contract=contract, paperless_billing=paperless,
        payment_method=payment, monthly_charges=monthly, total_charges=total,
    )
    result = predict_churn(customer)
    st.metric("Estimated churn probability", f"{result.churn_probability:.1%}")
    st.write(f"Risk category at the 0.5 threshold: **{result.risk_level}**")
    st.write("Largest model contributions (SHAP values for the churn class):")
    st.dataframe([factor for factor in result.top_factors], use_container_width=True)
    st.caption("Contributions describe model output, not causal effects. Validate and calibrate before operational use.")
