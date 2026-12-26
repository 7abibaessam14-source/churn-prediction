"""Streamlit dashboard: enter a telecom customer, see the churn probability and why the model says so.

Run:  py -m streamlit run app.py
"""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import explain  # noqa: E402

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")


@st.cache_resource
def get_model():
    return explain.load_model()


model = get_model()
metrics_file = explain.ROOT / "outputs" / "metrics.json"
metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}

st.title("Customer Churn Dashboard")
st.caption("Trained on the public IBM Telco dataset (7,043 customers). Change the customer on the left.")

yn = ["No", "Yes"]
with st.sidebar:
    st.header("Customer")
    inp = {
        "gender": st.selectbox("Gender", ["Female", "Male"]),
        "SeniorCitizen": 1 if st.selectbox("Senior citizen", yn) == "Yes" else 0,
        "Partner": st.selectbox("Has a partner", yn),
        "Dependents": st.selectbox("Has dependents", yn),
        "tenure": st.slider("Months with the company", 0, 72, 5),
        "Contract": st.selectbox("Contract", ["Month-to-month", "One year", "Two year"]),
        "PaperlessBilling": st.selectbox("Paperless billing", ["Yes", "No"]),
        "PaymentMethod": st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]),
        "MonthlyCharges": st.slider("Monthly charge", 18.0, 120.0, 85.0, 0.5),
        "PhoneService": st.selectbox("Phone service", ["Yes", "No"]),
        "MultipleLines": st.selectbox("Multiple lines", yn),
        "InternetService": st.selectbox("Internet service", ["Fiber optic", "DSL", "No"]),
    }
    for col in explain.INTERNET_ADDONS:
        inp[col] = st.selectbox(col, yn, key=col)
    st.caption("Total charges are estimated as months x monthly charge. Phone and internet add-ons are set to "
               "'No ... service' automatically when that service is 'No'.")

p = explain.predict(model, inp)
risk = explain.risk_level(p)

left, right = st.columns([1, 2])
with left:
    st.metric("Churn probability", f"{p:.1%}")
    st.progress(min(max(p, 0.0), 1.0))
    {"low": st.success, "medium": st.warning, "high": st.error}[risk](f"Risk level: {risk.upper()}")
    st.caption("Average churn rate in the data is 26.5%. Risk bands: low under 30%, medium under 60%, high above.")
with right:
    st.subheader("Why? What pushes this customer toward or away from leaving")
    contrib = explain.explain(model, inp)
    st.bar_chart(contrib["shap"], horizontal=True, color="#3E9A62")
    st.caption("SHAP values for this customer (log-odds). Positive bars push toward churn, negative bars push away.")

st.divider()
st.subheader("How good is the model?")
if metrics:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test ROC-AUC", metrics["test_roc_auc"])
    c2.metric("Test precision (at 0.5)", metrics["test_precision_at_0.5"])
    c3.metric("Test recall (at 0.5)", metrics["test_recall_at_0.5"])
    c4.metric("Plain logistic regression AUC", metrics["plain_logistic_regression_test_roc_auc"])
    st.caption(f"Model: {metrics['best_model']}. Measured on 1,409 customers held out from training. A simple logistic "
               "regression scores almost the same, so the model type matters little. This is a learning project, "
               "not a tool for real business decisions.")
else:
    st.info("Run `py src/churn.py` first to create outputs/metrics.json.")
