# Customer Churn Prediction

Predicts which telecom customers are likely to leave (churn) and explains why, using the public **IBM Telco Customer Churn** dataset (7,043 customers, 26.5% churned). Dataset: <https://github.com/IBM/telco-customer-churn-on-icp4d> (`data/Telco-Customer-Churn.csv`).

## What it does
1. Cleans the data (blank `TotalCharges` belong to brand-new customers with tenure 0, so they are set to 0).
2. Splits 80% train / 20% test, stratified, so both parts keep the same churn rate.
3. Compares Logistic Regression, Random Forest and XGBoost with 5-fold cross-validation on the **training part only**.
4. Tests the winner **once** on the untouched test part.
5. Explains the model with SHAP and saves the model (`outputs/churn_model.joblib`), the metrics and the SHAP plot.

## Results (real output of `py src/churn.py`)
| Model | 5-fold CV ROC-AUC (train) |
|---|---|
| Logistic Regression | 0.846 |
| Random Forest | 0.845 |
| XGBoost | 0.847 |

Chosen: XGBoost. On the unseen test set: **ROC-AUC 0.844**, PR-AUC 0.662, recall 0.79 and precision 0.52 at the 0.5 threshold.

**Honest note:** a plain Logistic Regression gets almost the same test ROC-AUC (0.842). On this dataset the model type matters little; the features carry the signal. XGBoost was kept because it won cross-validation and works well with SHAP.

## What drives churn (mean |SHAP|)
Month-to-month contract (0.66), short tenure (0.46), high monthly charges, no online security, fiber-optic internet, no tech support, electronic-check payment. In plain words: new customers on flexible month-to-month plans without support services leave most.

![SHAP summary](outputs/shap_summary.png)

## Run it
```
py -m pip install pandas scikit-learn xgboost shap matplotlib joblib streamlit pytest
py src/churn.py                  # trains, evaluates, writes outputs/
py -m pytest -q                  # 9 tests
py -m streamlit run app.py       # opens the dashboard
```

## Dashboard
Enter a customer on the left (contract, tenure, charges, services...) and the page shows the churn probability, a risk level, and a SHAP bar chart of what pushes **this** customer toward or away from leaving. Below it are the model's real test metrics.

![dashboard](outputs/dashboard.jpg)

Checked by running it: for the default customer (5 months, month-to-month, fiber, 85 monthly) it shows 86.6%; changing only the contract to "Two year" drops it to 33.8%. Notes: total charges are estimated as months x monthly charge, and phone/internet add-ons are set to "No ... service" automatically when that service is "No". It is a learning demo, not a tool for real business decisions.

## Files
- `src/churn.py` - the whole pipeline.
- `src/explain.py` - dashboard logic (prediction, input clean-up, per-customer SHAP).
- `app.py` - the Streamlit dashboard.
- `tests/` - cleaning, stratified split, unseen categories, model beats chance; dashboard logic (risky vs loyal customer, consistent inputs, SHAP direction).
- `outputs/` - model, `metrics.json`, `shap_summary.png`, `dashboard.jpg`.

## Limits
- One public dataset, one random split (no time ordering, so it does not show how the model ages).
- Precision at 0.5 is 0.52: about half of the customers flagged would not have left. A real campaign should choose the threshold from the cost of a retention offer.
