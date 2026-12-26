"""Logic used by the dashboard (kept separate from the UI so it can be tested)."""
from pathlib import Path

import joblib
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"

COLUMNS = [
    "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "gender", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)


def normalize(inputs: dict) -> dict:
    """Makes the answers consistent, like the real data: no phone -> 'No phone service'; no internet -> add-ons are
    'No internet service'. TotalCharges is estimated as tenure x monthly charge (the user does not know it)."""
    row = dict(inputs)
    if row["PhoneService"] == "No":
        row["MultipleLines"] = "No phone service"
    elif row["MultipleLines"] == "No phone service":
        row["MultipleLines"] = "No"
    for col in INTERNET_ADDONS:
        if row["InternetService"] == "No":
            row[col] = "No internet service"
        elif row[col] == "No internet service":
            row[col] = "No"
    row["TotalCharges"] = round(row["tenure"] * row["MonthlyCharges"], 2)
    return row


def risk_level(p: float) -> str:
    return "low" if p < 0.3 else ("medium" if p < 0.6 else "high")


def predict(model, inputs: dict) -> float:
    return float(model.predict_proba(pd.DataFrame([normalize(inputs)])[COLUMNS])[0, 1])


def readable(feature: str) -> str:
    """'cat__Contract_Month-to-month' -> 'Contract = Month-to-month'; 'num__tenure' -> 'tenure'."""
    name = feature.split("__", 1)[-1]
    for col in COLUMNS:
        if name.startswith(col + "_"):
            return f"{col} = {name[len(col) + 1:]}"
    return name


def explain(model, inputs: dict, top: int = 8) -> pd.DataFrame:
    """SHAP contribution of each input to this customer's churn score (log-odds; positive = pushes toward churn)."""
    row = pd.DataFrame([normalize(inputs)])[COLUMNS]
    prep, clf = model.named_steps["prep"], model.named_steps["model"]
    x = prep.transform(row)
    sv = shap.TreeExplainer(clf).shap_values(x)
    sv = sv[1] if isinstance(sv, list) else sv
    contrib = pd.Series(sv[0], index=[readable(f) for f in prep.get_feature_names_out()])
    return contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top).rename("shap").to_frame()
