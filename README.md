# Customer Churn Prediction using Machine Learning

End-to-end ML pipeline for predicting telecom customer churn.

**Stack:** Python · Scikit-learn · XGBoost · Pandas · SMOTE (imbalanced-learn) · Matplotlib · Seaborn

## What it does

Running `churn_prediction.py` executes the full pipeline in one go:

1. **Data generation** — creates a realistic 5,000-row synthetic telecom customer dataset
   (structured like the classic Telco Customer Churn schema: demographics, contract type,
   services subscribed, billing info) with a ~26% churn rate, matching real-world telecom
   churn benchmarks. Swap in a real CSV by setting `USE_SYNTHETIC_DATA = False` and pointing
   `DATA_PATH` to your file (must include a `Churn` Yes/No column) — the rest of the pipeline
   is schema-compatible.

2. **EDA** — churn class distribution, tenure-vs-churn boxplots, churn rate by contract type,
   monthly charges distribution by churn status, and a correlation heatmap.

3. **Feature engineering** — derives `AvgMonthlySpend`, `IsNewCustomer` (tenure ≤ 6 months),
   `NumAddOnServices` (count of subscribed add-ons), and `TenureGroup` (binned tenure);
   label-encodes all categorical fields.

4. **Class imbalance — SMOTE** — since churners are the minority class (~26%), SMOTE
   oversampling is applied to the *training set only* (test set stays untouched to avoid
   leakage) before model fitting.

5. **Model benchmarking** — trains and compares three classifiers on ROC-AUC, F1-score,
   accuracy, precision, and recall on a held-out 20% test set:
   - Logistic Regression (baseline, interpretable)
   - Random Forest (300 trees)
   - XGBoost (gradient boosting)

6. **Best model selection** — chosen by ROC-AUC (primary) with F1-score as tie-breaker,
   since churn prediction cares about ranking risk (AUC) as well as balanced performance
   on the minority class (F1).

7. **Churn driver analysis** — feature importances (or coefficients, if Logistic Regression
   wins) are extracted and ranked to identify the top churn drivers for actionable retention
   strategy.

## Results (sample run)

| Model               | ROC-AUC | F1-Score | Accuracy |
|----------------------|---------|----------|----------|
| Random Forest         | 0.718  | 0.486    | 0.714    |
| Logistic Regression   | 0.717  | 0.504    | 0.656    |
| XGBoost                | 0.704  | 0.391    | 0.714    |

**Top churn drivers:** Contract type (by far the strongest driver), tenure / tenure group,
average monthly spend, total & monthly charges, and payment method — consistent with
well-documented telecom churn patterns (month-to-month customers on electronic-check
billing with low tenure churn the most).

> Results vary slightly on re-run since the dataset is synthetically generated. Swap in a
> real dataset (e.g. IBM Telco Customer Churn) to reproduce this pipeline on production data.

## How to run

```bash
pip install -r requirements.txt
python churn_prediction.py
```

This generates `data/telecom_churn.csv`, 8 charts in `plots/`, and 2 result CSVs in
`outputs/` (all gitignored — regenerated on every run).

## Project structure

```
customer-churn-prediction/
├── churn_prediction.py    # full pipeline: data gen → EDA → FE → SMOTE → modeling → driver analysis
├── requirements.txt
├── .gitignore
└── README.md
```
