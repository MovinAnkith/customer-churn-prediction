"""
================================================================================
 Customer Churn Prediction using Machine Learning
 Author: Movin Ankith
================================================================================
 End-to-end pipeline in a single file:
   1. Synthetic telecom churn dataset generation (swap in a real CSV if you have one)
   2. Exploratory Data Analysis (EDA)
   3. Feature Engineering
   4. Class imbalance handling with SMOTE
   5. Model benchmarking: Logistic Regression, Random Forest, XGBoost
   6. Best model selection by ROC-AUC & F1-score
   7. Churn driver analysis (feature importance)

 Usage:
   pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn
   python churn_prediction.py

 To use your own dataset instead of the synthetic generator, place a CSV with a
 "Churn" column (Yes/No) at DATA_PATH and set USE_SYNTHETIC_DATA = False below.
================================================================================
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_curve
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
USE_SYNTHETIC_DATA = True
DATA_PATH = "data/telecom_churn.csv"
PLOTS_DIR = "plots"
OUTPUTS_DIR = "outputs"
RANDOM_STATE = 42
N_SAMPLES = 5000

os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
np.random.seed(RANDOM_STATE)


# ============================================================================
# 1. DATA GENERATION (synthetic, Telco-Customer-Churn-style schema)
# ============================================================================
def generate_synthetic_data(n=N_SAMPLES):
    gender = np.random.choice(["Male", "Female"], n)
    senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], n, p=[0.3, 0.7])

    tenure = np.clip(np.random.gamma(shape=2.0, scale=15, size=n).astype(int), 0, 72)

    contract = np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.24, 0.21])
    paperless_billing = np.random.choice(["Yes", "No"], n, p=[0.59, 0.41])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )

    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    phone_service = np.random.choice(["Yes", "No"], n, p=[0.9, 0.1])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        np.random.choice(["Yes", "No"], n, p=[0.42, 0.58])
    )

    def service_col(p_yes=0.4):
        return np.where(
            internet_service == "No", "No internet service",
            np.random.choice(["Yes", "No"], n, p=[p_yes, 1 - p_yes])
        )

    online_security = service_col(0.29)
    online_backup = service_col(0.34)
    device_protection = service_col(0.34)
    tech_support = service_col(0.29)
    streaming_tv = service_col(0.38)
    streaming_movies = service_col(0.39)

    base_charge = np.where(internet_service == "Fiber optic", 70,
                   np.where(internet_service == "DSL", 45, 20))
    addon_count = (
        (online_security == "Yes").astype(int) + (online_backup == "Yes").astype(int) +
        (device_protection == "Yes").astype(int) + (tech_support == "Yes").astype(int) +
        (streaming_tv == "Yes").astype(int) + (streaming_movies == "Yes").astype(int)
    )
    monthly_charges = np.clip(base_charge + addon_count * 5.5 + np.random.normal(0, 5, n), 18.25, 118.75)
    total_charges = np.clip(np.round(monthly_charges * tenure + np.random.normal(0, 20, n), 2), 0, None)

    # Churn probability model (drives realistic feature relationships)
    logit = (
        -2.5
        + 1.9 * (contract == "Month-to-month")
        + 0.5 * (contract == "One year")
        - 0.03 * tenure
        + 0.012 * monthly_charges
        + 0.55 * (internet_service == "Fiber optic")
        + 0.4 * (payment_method == "Electronic check")
        - 0.35 * (tech_support == "Yes")
        - 0.3 * (online_security == "Yes")
        + 0.25 * senior_citizen
        - 0.2 * (partner == "Yes")
        - 0.15 * (dependents == "Yes")
        + np.random.normal(0, 0.6, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    churn_label = np.where(np.random.rand(n) < prob, "Yes", "No")

    df = pd.DataFrame({
        "customerID": [f"CUST-{10000+i}" for i in range(n)],
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": np.round(monthly_charges, 2),
        "TotalCharges": total_charges,
        "Churn": churn_label,
    })
    return df


# ============================================================================
# MAIN PIPELINE
# ============================================================================
def main():
    # ------------------------------------------------------------------
    # 1. LOAD DATA
    # ------------------------------------------------------------------
    if USE_SYNTHETIC_DATA or not os.path.exists(DATA_PATH):
        print("Generating synthetic telecom churn dataset...")
        df = generate_synthetic_data()
        df.to_csv(DATA_PATH, index=False)
    else:
        print(f"Loading dataset from {DATA_PATH} ...")
        df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    # ------------------------------------------------------------------
    # 2. EDA
    # ------------------------------------------------------------------
    print("\n--- EDA ---")
    print(df["Churn"].value_counts())
    print(df.isnull().sum().sum(), "missing values")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    df["Churn"].value_counts().plot(kind="bar", ax=axes[0], color=["#4C72B0", "#DD8452"])
    axes[0].set_title("Churn Class Distribution (Imbalanced)")
    axes[0].set_xlabel("Churn"); axes[0].set_ylabel("Count")
    sns.boxplot(data=df, x="Churn", y="tenure", ax=axes[1])
    axes[1].set_title("Tenure vs Churn")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/01_churn_distribution.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    churn_by_contract = df.groupby("Contract")["Churn"].apply(lambda x: (x == "Yes").mean())
    churn_by_contract.sort_values().plot(kind="barh", ax=ax, color="#C44E52")
    ax.set_xlabel("Churn Rate"); ax.set_title("Churn Rate by Contract Type")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/02_churn_by_contract.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True, alpha=0.4, ax=ax)
    ax.set_title("Monthly Charges Distribution by Churn Status")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/03_monthly_charges_dist.png", dpi=150)
    plt.close()

    df_corr = df.copy()
    df_corr["Churn_num"] = (df_corr["Churn"] == "Yes").astype(int)
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn_num"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(df_corr[numeric_cols].corr(), annot=True, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/04_correlation_heatmap.png", dpi=150)
    plt.close()
    print(f"EDA plots saved to {PLOTS_DIR}/")

    # ------------------------------------------------------------------
    # 3. FEATURE ENGINEERING
    # ------------------------------------------------------------------
    data = df.drop(columns=["customerID"]).copy()

    data["AvgMonthlySpend"] = data["TotalCharges"] / data["tenure"].replace(0, 1)
    data["IsNewCustomer"] = (data["tenure"] <= 6).astype(int)
    data["NumAddOnServices"] = (
        (data["OnlineSecurity"] == "Yes").astype(int) +
        (data["OnlineBackup"] == "Yes").astype(int) +
        (data["DeviceProtection"] == "Yes").astype(int) +
        (data["TechSupport"] == "Yes").astype(int) +
        (data["StreamingTV"] == "Yes").astype(int) +
        (data["StreamingMovies"] == "Yes").astype(int)
    )
    data["TenureGroup"] = pd.cut(
        data["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0-12mo", "13-24mo", "25-48mo", "49-72mo"]
    )

    target = (data["Churn"] == "Yes").astype(int)
    data = data.drop(columns=["Churn"])

    cat_cols = data.select_dtypes(include="object").columns.tolist() + ["TenureGroup"]
    cat_cols = list(dict.fromkeys(cat_cols))
    for col in cat_cols:
        data[col] = LabelEncoder().fit_transform(data[col].astype(str))

    X, y = data, target
    print(f"\nFeature matrix: {X.shape}, Target balance: {y.value_counts(normalize=True).to_dict()}")

    # ------------------------------------------------------------------
    # 4. TRAIN/TEST SPLIT + SCALING
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ------------------------------------------------------------------
    # 5. SMOTE (train set only)
    # ------------------------------------------------------------------
    print("\n--- Applying SMOTE ---")
    print("Before SMOTE:", np.bincount(y_train))
    X_train_res, y_train_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train_scaled, y_train)
    print("After SMOTE:", np.bincount(y_train_res))

    # ------------------------------------------------------------------
    # 6. MODEL BENCHMARKING
    # ------------------------------------------------------------------
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10,
                                                 random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                  eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
    }

    results, roc_data, trained_models = [], {}, {}

    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        auc = roc_auc_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)
        results.append({
            "Model": name, "ROC-AUC": auc, "F1-Score": f1,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
        })
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, auc)
        trained_models[name] = model
        print(f"\n{name}:")
        print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    print("\n=== MODEL COMPARISON ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(f"{OUTPUTS_DIR}/model_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # 7. BEST MODEL SELECTION
    # ------------------------------------------------------------------
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    print(f"\nBest model selected: {best_model_name}")

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison"); ax.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/05_roc_comparison.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    results_df.set_index("Model")[["ROC-AUC", "F1-Score", "Accuracy"]].plot(kind="bar", ax=ax)
    ax.set_title("Model Performance Comparison"); ax.set_ylabel("Score"); ax.set_ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/06_model_comparison.png", dpi=150)
    plt.close()

    y_pred_best = best_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred_best)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {best_model_name}")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/07_confusion_matrix.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------
    # 8. CHURN DRIVER ANALYSIS
    # ------------------------------------------------------------------
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    else:
        importances = pd.Series(np.abs(best_model.coef_[0]), index=X.columns).sort_values(ascending=False)

    top10 = importances.head(10)
    fig, ax = plt.subplots(figsize=(8, 6))
    top10.sort_values().plot(kind="barh", ax=ax, color="#55A868")
    ax.set_title(f"Top 10 Churn Drivers — {best_model_name}")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/08_feature_importance.png", dpi=150)
    plt.close()

    print("\n=== TOP CHURN DRIVERS ===")
    print(top10.to_string())
    top10.to_csv(f"{OUTPUTS_DIR}/top_churn_drivers.csv")

    print(f"\nPipeline complete. Outputs saved to {OUTPUTS_DIR}/ and {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
