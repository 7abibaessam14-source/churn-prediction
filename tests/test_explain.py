import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import explain  # noqa: E402

RISKY = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0,
}
SAFE = {**RISKY, "tenure": 60, "Contract": "Two year", "InternetService": "DSL", "MonthlyCharges": 40.0,
        "PaymentMethod": "Credit card (automatic)", "Partner": "Yes", "Dependents": "Yes", "OnlineSecurity": "Yes", "TechSupport": "Yes"}


@pytest.fixture(scope="module")
def model():
    return explain.load_model()


def test_risky_customer_scores_higher_than_loyal_one(model):
    assert explain.predict(model, RISKY) > 0.6
    assert explain.predict(model, SAFE) < 0.2


def test_normalize_makes_answers_consistent():
    row = explain.normalize({**RISKY, "PhoneService": "No", "MultipleLines": "Yes", "InternetService": "No", "StreamingTV": "Yes"})
    assert row["MultipleLines"] == "No phone service"
    assert all(row[c] == "No internet service" for c in explain.INTERNET_ADDONS)
    assert row["TotalCharges"] == round(2 * 95.0, 2)


def test_risk_bands():
    assert [explain.risk_level(p) for p in (0.1, 0.45, 0.9)] == ["low", "medium", "high"]


def test_readable_feature_names():
    assert explain.readable("cat__Contract_Month-to-month") == "Contract = Month-to-month"
    assert explain.readable("num__tenure") == "tenure"


def test_explanation_matches_the_prediction_direction(model):
    contrib = explain.explain(model, RISKY)
    assert len(contrib) == 8
    assert (contrib["shap"].abs().diff().dropna() <= 1e-9).all()  # sorted by size
    assert contrib.loc["Contract = Month-to-month", "shap"] > 0  # month-to-month pushes toward churn
    safe = explain.explain(model, SAFE, top=20)
    assert safe.loc["Contract = Two year", "shap"] < 0  # two-year contract pushes away from churn
