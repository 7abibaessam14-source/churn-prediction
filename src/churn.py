"""Customer churn prediction on the public IBM Telco dataset.

Steps: load and clean -> split (stratified) -> compare 3 models with cross-validation on the TRAINING part only
-> evaluate the chosen model ONCE on the untouched test part -> explain it with SHAP -> save model and metrics.

Run:  py src/churn.py
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Telco-Customer-Churn.csv"
OUT = ROOT / "outputs"
SEED = 42

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def load_and_clean(path: Path = DATA) -> pd.DataFrame:
    """Reads the CSV, fixes TotalCharges (it is text with blanks for brand-new customers) and makes Churn 0/1."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # the blank TotalCharges rows are customers with tenure 0, they have not been billed yet: charge is really 0
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df.drop(columns=["customerID"])


def split(df: pd.DataFrame, test_size: float = 0.2):
    X, y = df[NUMERIC + CATEGORICAL], df["Churn"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def make_pipeline(model) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
    return Pipeline([("prep", prep), ("model", model)])


def candidate_models(pos_weight: float) -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                                 scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED),
    }


def main() -> dict:
    OUT.mkdir(exist_ok=True)
    df = load_and_clean()
    X_train, X_test, y_train, y_test = split(df)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"rows: {len(df)} | churn rate: {df['Churn'].mean():.1%} | train {len(X_train)} / test {len(X_test)}")

    # 1) compare models with 5-fold cross-validation on the training data only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {}
    for name, model in candidate_models(pos_weight).items():
        s = cross_val_score(make_pipeline(model), X_train, y_train, cv=cv, scoring="roc_auc")
        scores[name] = (float(s.mean()), float(s.std()))
        print(f"  CV ROC-AUC {name:<20} {s.mean():.3f} (+/- {s.std():.3f})")
    best_name = max(scores, key=lambda k: scores[k][0])

    # 2) fit the best on the full training part and test it once
    best = make_pipeline(candidate_models(pos_weight)[best_name]).fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    baseline_auc = float(roc_auc_score(y_test, make_pipeline(LogisticRegression(max_iter=2000)).fit(X_train, y_train).predict_proba(X_test)[:, 1]))
    metrics = {
        "dataset": "IBM Telco Customer Churn (7,043 customers)",
        "best_model": best_name,
        "cv_roc_auc": {k: round(v[0], 4) for k, v in scores.items()},
        "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "test_precision_at_0.5": round(float(precision_score(y_test, pred)), 4),
        "test_recall_at_0.5": round(float(recall_score(y_test, pred)), 4),
        "plain_logistic_regression_test_roc_auc": round(baseline_auc, 4),
        "churn_rate_test": round(float(y_test.mean()), 4),
    }
    print(json.dumps(metrics, indent=2))

    # 3) explain with SHAP (works for the tree models; for logistic regression we skip it)
    if best_name in ("XGBoost", "Random Forest"):
        Xt = best.named_steps["prep"].transform(X_test)
        names = best.named_steps["prep"].get_feature_names_out()
        explainer = shap.TreeExplainer(best.named_steps["model"])
        sv = explainer.shap_values(Xt)
        sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if getattr(sv, "ndim", 2) == 3 else sv)
        plt.figure()
        shap.summary_plot(sv, Xt, feature_names=names, max_display=12, show=False)
        plt.tight_layout()
        plt.savefig(OUT / "shap_summary.png", dpi=150)
        plt.close()
        top = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False).head(8)
        metrics["top_shap_features"] = {k: round(float(v), 4) for k, v in top.items()}
        print("top features by mean |SHAP|:", metrics["top_shap_features"])

    joblib.dump(best, OUT / "churn_model.joblib")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    main()
