import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import churn  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return churn.load_and_clean()


def test_cleaning(df):
    assert len(df) == 7043
    assert "customerID" not in df.columns
    assert df["TotalCharges"].isna().sum() == 0
    assert set(df["Churn"].unique()) == {0, 1}
    # brand-new customers (tenure 0) have not been billed yet
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()


def test_split_is_stratified_and_has_no_overlap(df):
    X_train, X_test, y_train, y_test = churn.split(df)
    assert abs(len(X_test) / len(df) - 0.2) < 0.01
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_pipeline_gives_probabilities_and_handles_unseen_category(df):
    X_train, X_test, y_train, _ = churn.split(df)
    pipe = churn.make_pipeline(LogisticRegression(max_iter=2000)).fit(X_train, y_train)
    new = X_test.head(5).copy()
    new.loc[new.index[0], "PaymentMethod"] = "A payment method never seen in training"
    p = pipe.predict_proba(new)[:, 1]
    assert p.shape == (5,)
    assert np.all((p >= 0) & (p <= 1))


def test_saved_model_beats_chance_on_unseen_data(df):
    model_path = ROOT / "outputs" / "churn_model.joblib"
    assert model_path.exists(), "run  py src/churn.py  first"
    _, X_test, _, y_test = churn.split(df)
    auc = roc_auc_score(y_test, joblib.load(model_path).predict_proba(X_test)[:, 1])
    assert auc > 0.80
