"""Script to generate the comprehensive Jupyter Notebook for EDA, Model Training, and Metric Justification."""
from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parent / "churn_analysis_and_model.ipynb"

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Adept Tech Solutions — Customer Churn Analysis & Risk Prediction\n",
            "### AI Engineer Assessment: Autonomous Data Analyst\n",
            "\n",
            "This notebook provides the complete exploratory data analysis (EDA), data cleaning decisions, model training, metric selection justification, and model export for the Telecom Customer Churn dataset."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.compose import ColumnTransformer\n",
            "from sklearn.pipeline import Pipeline\n",
            "from sklearn.impute import SimpleImputer\n",
            "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.ensemble import RandomForestClassifier\n",
            "from sklearn.metrics import (\n",
            "    roc_auc_score, average_precision_score, classification_report, \n",
            "    confusion_matrix, roc_curve, precision_recall_curve, brier_score_loss\n",
            ")\n",
            "import joblib\n",
            "from pathlib import Path\n",
            "\n",
            "# Visual styling\n",
            "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
            "pd.set_option('display.max_columns', 30)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Data Loading and Initial Audit\n",
            "Let's load the raw dataset and inspect its structure, dimensions, column data types, and any formatting anomalies."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "raw_df = pd.read_csv('data.csv')\n",
            "print(f\"Dataset Shape: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns\")\n",
            "print(\"\\n--- First 3 Records ---\")\n",
            "display(raw_df.head(3))\n",
            "print(\"\\n--- Data Types & Non-Null Counts ---\")\n",
            "print(raw_df.info())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Data Issues Discovered in Audit:\n",
            "1. **`TotalCharges` String Anomaly**: `TotalCharges` is stored as an `object` (string) dtype instead of `float64`. This is caused by 11 records having blank whitespace characters (`\" \"`). These 11 records correspond to new customers where `tenure == 0`.\n",
            "2. **Target Encoding**: `Churn` is stored as string `'Yes'`/`'No'`. We map it to binary integers (`1` and `0`).\n",
            "3. **Categorical Features**: Features like `No internet service` and `No phone service` represent specific service absence. One-hot encoding should preserve these distinct subcategories.\n",
            "4. **Class Imbalance**: The churn rate is approximately 26.5%, meaning retained customers outnumber churners ~3:1."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Inspect the TotalCharges whitespace issue\n",
            "blank_total_charges = raw_df[raw_df['TotalCharges'].astype(str).str.strip() == '']\n",
            "print(f\"Number of records with blank TotalCharges: {len(blank_total_charges)}\")\n",
            "display(blank_total_charges[['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']])"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Robust Data Cleaning Pipeline\n",
            "We convert `TotalCharges` to numeric, imputing 0 for `tenure == 0` customers, cast numeric fields, and map `Churn`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def clean_telecom_data(df: pd.DataFrame) -> pd.DataFrame:\n",
            "    cleaned = df.copy()\n",
            "    # Clean TotalCharges\n",
            "    cleaned['TotalCharges'] = pd.to_numeric(cleaned['TotalCharges'].astype(str).str.strip(), errors='coerce')\n",
            "    # Impute tenure==0 with 0.0, rest with median\n",
            "    cleaned.loc[cleaned['tenure'] == 0, 'TotalCharges'] = 0.0\n",
            "    cleaned['TotalCharges'] = cleaned['TotalCharges'].fillna(cleaned['MonthlyCharges'] * cleaned['tenure'])\n",
            "    \n",
            "    # Cast numeric types\n",
            "    cleaned['MonthlyCharges'] = pd.to_numeric(cleaned['MonthlyCharges'], errors='coerce')\n",
            "    cleaned['tenure'] = pd.to_numeric(cleaned['tenure'], errors='coerce').astype(int)\n",
            "    cleaned['SeniorCitizen'] = pd.to_numeric(cleaned['SeniorCitizen'], errors='coerce').astype(int)\n",
            "    \n",
            "    # Map target Churn to 0/1\n",
            "    if 'Churn' in cleaned.columns:\n",
            "        cleaned['Churn'] = cleaned['Churn'].astype(str).str.strip().str.lower().map({'yes': 1, 'no': 0}).fillna(0).astype(int)\n",
            "        \n",
            "    return cleaned\n",
            "\n",
            "df = clean_telecom_data(raw_df)\n",
            "print(\"Cleaned Data Summary:\")\n",
            "print(df.describe())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Exploratory Data Analysis (EDA)\n",
            "Let's visualize key driver relationships and segment distributions."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
            "\n",
            "# 1. Target Distribution\n",
            "churn_counts = df['Churn'].value_counts()\n",
            "axes[0].pie(churn_counts, labels=['Retained (0)', 'Churned (1)'], autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)\n",
            "axes[0].set_title('Churn Target Distribution (~26.5% Churn)')\n",
            "\n",
            "# 2. Churn by Contract Type\n",
            "contract_churn = df.groupby('Contract')['Churn'].mean() * 100\n",
            "contract_churn.plot(kind='bar', ax=axes[1], color='#3498db')\n",
            "axes[1].set_title('Churn Rate by Contract Type (%)')\n",
            "axes[1].set_ylabel('Churn Rate (%)')\n",
            "axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)\n",
            "\n",
            "# 3. Tenure Distribution by Churn Status\n",
            "sns.kdeplot(data=df, x='tenure', hue='Churn', common_norm=False, fill=True, ax=axes[2], palette=['#2ecc71', '#e74c3c'])\n",
            "axes[2].set_title('Tenure Distribution by Churn Status')\n",
            "axes[2].set_xlabel('Tenure (Months)')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Modeling & Metric Selection Justification\n",
            "\n",
            "### Metric Choice: ROC-AUC as Primary Metric\n",
            "In customer churn prediction, **ROC-AUC (Area Under the Receiver Operating Characteristic Curve)** is the most appropriate primary evaluation metric for the following business and statistical reasons:\n",
            "1. **Threshold Independence & Risk Ranking**: Churn retention campaigns do not operate on a fixed 0.5 binary threshold. Retention teams prioritize outreach to the top N% highest-risk customers. ROC-AUC evaluates the model's ability to rank high-risk customers above low-risk customers across *all* possible decision thresholds.\n",
            "2. **Robustness to Class Imbalance**: In an imbalanced dataset (~26.5% churn), raw Accuracy is misleading (a naive classifier predicting 0 gets 73.5% accuracy). ROC-AUC measures true positive rate against false positive rate without being inflated by majority class volume.\n",
            "3. **Secondary Metrics**: We monitor **PR-AUC** (Precision-Recall Area), **Recall at threshold** (to catch at-risk customers), and **Brier Score** (probability calibration)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Feature separation\n",
            "feature_cols = [c for c in df.columns if c not in ['customerID', 'Churn']]\n",
            "X = df[feature_cols]\n",
            "y = df['Churn']\n",
            "\n",
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            "    X, y, test_size=0.20, random_state=42, stratify=y\n",
            ")\n",
            "\n",
            "num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']\n",
            "cat_cols = [c for c in feature_cols if c not in num_cols]\n",
            "\n",
            "preprocessor = ColumnTransformer(\n",
            "    transformers=[\n",
            "        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols),\n",
            "        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat_cols)\n",
            "    ]\n",
            ")\n",
            "\n",
            "model = Pipeline([\n",
            "    ('preprocessor', preprocessor),\n",
            "    ('classifier', LogisticRegression(C=0.1, max_iter=2000, class_weight='balanced', random_state=42))\n",
            "])\n",
            "\n",
            "model.fit(X_train, y_train)\n",
            "y_prob = model.predict_proba(X_test)[:, 1]\n",
            "y_pred = model.predict(X_test)\n",
            "\n",
            "auc = roc_auc_score(y_test, y_prob)\n",
            "pr_auc = average_precision_score(y_test, y_prob)\n",
            "brier = brier_score_loss(y_test, y_prob)\n",
            "\n",
            "print(f\"=== Model Test Performance ===\")\n",
            "print(f\"ROC-AUC Score:        {auc:.4f}\")\n",
            "print(f\"PR-AUC Score:         {pr_auc:.4f}\")\n",
            "print(f\"Brier Score (Calib):  {brier:.4f}\")\n",
            "print(\"\\nClassification Report:\")\n",
            "print(classification_report(y_test, y_pred))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Model Interpretability & Factor Attribution\n",
            "Let's inspect model coefficients to understand global feature importance."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "ohe_names = model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['ohe'].get_feature_names_out(cat_cols)\n",
            "all_features = num_cols + list(ohe_names)\n",
            "coefs = model.named_steps['classifier'].coef_[0]\n",
            "\n",
            "feat_df = pd.DataFrame({'feature': all_features, 'coefficient': coefs})\n",
            "feat_df['abs_coef'] = feat_df['coefficient'].abs()\n",
            "feat_df = feat_df.sort_values(by='coefficient', ascending=False)\n",
            "\n",
            "plt.figure(figsize=(10, 6))\n",
            "top_drivers = pd.concat([feat_df.head(6), feat_df.tail(6)])\n",
            "colors = ['#e74c3c' if c > 0 else '#2ecc71' for c in top_drivers['coefficient']]\n",
            "plt.barh(top_drivers['feature'], top_drivers['coefficient'], color=colors)\n",
            "plt.title('Top Churn Drivers (Red) vs Protective Factors (Green)')\n",
            "plt.xlabel('Logistic Regression Coefficient (Log-Odds Impact)')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Export Production Model Artifact\n",
            "We save the full serialized pipeline to `backend/artifacts/churn_model.joblib` for live serving in the FastAPI application and LangGraph agent."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "export_dir = Path('../backend/artifacts')\n",
            "export_dir.mkdir(parents=True, exist_ok=True)\n",
            "model_path = export_dir / 'churn_model.joblib'\n",
            "joblib.dump(model, model_path)\n",
            "print(f\"Production model successfully saved to: {model_path}\")"
        ]
    }
]

notebook_dict = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    json.dump(notebook_dict, f, indent=2)

print(f"Jupyter Notebook successfully written to: {NOTEBOOK_PATH}")
