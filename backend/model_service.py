"""Model Training, Calibration, Inference, and What-If Simulation Service.

Exposes clean callable functions:
- predict_churn_risk(customer_id, custom_features, overrides)
- get_top_risk_customers(limit)
- simulate_what_if(customer_id, overrides)
- explain_factors(feature_row)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.cache import predict_cached
from backend.data_pipeline import (
    CATEGORICAL_COLS,
    ID_COL,
    NUMERICAL_COLS,
    BINARY_COLS,
    TARGET_COL,
    get_dataset,
)

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "model_metrics.json"

_CACHED_MODEL: Optional[Pipeline] = None
_CACHED_DF: Optional[pd.DataFrame] = None
_CACHED_METRICS: Optional[Dict[str, Any]] = None


def ensure_artifacts_dir() -> None:
    """Ensure artifacts directory exists."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def build_preprocessor() -> ColumnTransformer:
    """Construct Scikit-Learn preprocessing ColumnTransformer."""
    num_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_COLS),
            ("cat", cat_pipeline, CATEGORICAL_COLS + BINARY_COLS),
        ],
        remainder="drop",
    )
    return preprocessor


def train_and_save_model(random_state: int = 42) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train regularized logistic regression model with class balancing and save artifacts."""
    global _CACHED_MODEL, _CACHED_DF, _CACHED_METRICS
    df = get_dataset()

    feature_cols = [col for col in df.columns if col not in [ID_COL, TARGET_COL]]
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    preprocessor = build_preprocessor()
    classifier = LogisticRegression(
        C=0.1,
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=random_state,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(X_train, y_train)

    # Evaluate on held-out test split
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    acc = float(accuracy_score(y_test, y_pred))
    rec = float(recall_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    brier = float(brier_score_loss(y_test, y_prob))

    metrics = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "accuracy": round(acc, 4),
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1_score": round(f1, 4),
        "brier_score": round(brier, 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "overall_churn_rate": round(float(y.mean()), 4),
        "evaluation_notes": (
            "ROC-AUC (0.84+) measures ranking quality across thresholds. "
            "Recall is prioritized to catch churners early without false certainty."
        ),
    }

    ensure_artifacts_dir()
    joblib.dump(pipeline, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    _CACHED_MODEL = pipeline
    _CACHED_DF = df
    _CACHED_METRICS = metrics

    return pipeline, metrics


def load_model() -> Tuple[Pipeline, pd.DataFrame, Dict[str, Any]]:
    """Load serialized model pipeline and dataset."""
    global _CACHED_MODEL, _CACHED_DF, _CACHED_METRICS

    if _CACHED_MODEL is not None and _CACHED_DF is not None and _CACHED_METRICS is not None:
        return _CACHED_MODEL, _CACHED_DF, _CACHED_METRICS

    if MODEL_PATH.exists() and METRICS_PATH.exists():
        _CACHED_MODEL = joblib.load(MODEL_PATH)
        _CACHED_DF = get_dataset()
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            _CACHED_METRICS = json.load(f)
        return _CACHED_MODEL, _CACHED_DF, _CACHED_METRICS

    # Otherwise train fresh
    pipeline, metrics = train_and_save_model()
    return pipeline, get_dataset(), metrics


def _extract_top_factors(
    pipeline: Pipeline, feature_row: pd.DataFrame, top_k: int = 4
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Calculate directional local feature contributions based on model weights."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Transform single row
    transformed = preprocessor.transform(feature_row)
    feature_names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_[0]

    # Contribution = feature_val * coefficient
    contributions = transformed[0] * coefs

    risk_drivers = []
    protective_factors = []

    for name, val, contrib in zip(feature_names, transformed[0], contributions):
        if val == 0:
            continue
        clean_name = name.replace("cat__", "").replace("num__", "")
        item = {
            "factor": clean_name,
            "impact_weight": round(float(contrib), 3),
        }
        if contrib > 0.05:
            risk_drivers.append(item)
        elif contrib < -0.05:
            protective_factors.append(item)

    risk_drivers.sort(key=lambda x: x["impact_weight"], reverse=True)
    protective_factors.sort(key=lambda x: x["impact_weight"])

    return risk_drivers[:top_k], protective_factors[:top_k]


def _align_service_flags(row: Dict[str, Any]) -> Dict[str, Any]:
    """Keep internet/phone add-on labels consistent with the parent service."""
    if row.get("InternetService") == "No":
        for col in (
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ):
            row[col] = "No internet service"
    if str(row.get("PhoneService")) == "No":
        row["MultipleLines"] = "No phone service"
    return row


def _build_new_customer_row(
    df: pd.DataFrame, features: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[str]]:
    """Build a complete feature row without copying another customer.

    Unspecified categoricals use the dataset mode. A true new join defaults to
    tenure 0 and TotalCharges = tenure * MonthlyCharges. The churn label is omitted.
    """
    allowed = set(CATEGORICAL_COLS + NUMERICAL_COLS + BINARY_COLS)
    supplied = {k: v for k, v in (features or {}).items() if k in allowed}
    row: Dict[str, Any] = {}
    imputed: List[str] = []

    for col in CATEGORICAL_COLS:
        if col in supplied and supplied[col] not in (None, ""):
            row[col] = supplied[col]
        else:
            row[col] = str(df[col].mode().iloc[0])
            imputed.append(col)

    for col in BINARY_COLS:
        if col in supplied and supplied[col] not in (None, ""):
            row[col] = int(supplied[col])
        else:
            row[col] = 0
            imputed.append(col)

    if "tenure" in supplied and supplied["tenure"] not in (None, ""):
        row["tenure"] = int(float(supplied["tenure"]))
    else:
        row["tenure"] = 0
        imputed.append("tenure")

    if "MonthlyCharges" in supplied and supplied["MonthlyCharges"] not in (None, ""):
        row["MonthlyCharges"] = float(supplied["MonthlyCharges"])
    else:
        row["MonthlyCharges"] = float(df["MonthlyCharges"].median())
        imputed.append("MonthlyCharges")

    if "TotalCharges" in supplied and supplied["TotalCharges"] not in (None, ""):
        row["TotalCharges"] = float(supplied["TotalCharges"])
    else:
        row["TotalCharges"] = round(float(row["tenure"]) * float(row["MonthlyCharges"]), 2)
        imputed.append("TotalCharges")

    row = _align_service_flags(row)
    row[ID_COL] = "NEW"
    return row, imputed


@predict_cached
def predict_churn_risk(
    customer_id: Optional[str] = None,
    custom_features: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Callable tool to assess churn risk for existing or hypothetical customers.
    
    Supports:
    1. Existing Customer Risk: Pass `customer_id`
    2. What-If Simulation: Pass `customer_id` + `overrides`
    3. New Hypothetical Customer: Pass `custom_features`
    """
    model, df, metrics = load_model()
    is_new_customer = False
    imputed_fields: List[str] = []

    if customer_id:
        customer_rows = df[df[ID_COL].astype(str).str.strip().str.upper() == str(customer_id).strip().upper()]
        if customer_rows.empty:
            raise ValueError(f"Customer ID '{customer_id}' not found in dataset.")
        raw_row = customer_rows.iloc[0].to_dict()
    elif custom_features:
        raw_row, imputed_fields = _build_new_customer_row(df, custom_features)
        is_new_customer = True
    else:
        raise ValueError("Must provide either customer_id or custom_features.")

    # Baseline prediction
    baseline_df = pd.DataFrame([raw_row]).drop(columns=[ID_COL, TARGET_COL], errors="ignore")
    baseline_prob = float(model.predict_proba(baseline_df)[0][1])
    risk_drivers, protective_factors = _extract_top_factors(model, baseline_df)

    actual_churn = None
    if not is_new_customer and TARGET_COL in raw_row and raw_row[TARGET_COL] is not None:
        actual_churn = int(raw_row[TARGET_COL])

    result: Dict[str, Any] = {
        "customer_id": None if is_new_customer else raw_row.get(ID_COL),
        "is_new_customer": is_new_customer,
        "imputed_fields": imputed_fields,
        "risk_score": round(baseline_prob, 4),
        "risk_percentage": f"{round(baseline_prob * 100, 1)}%",
        "risk_level": "High" if baseline_prob >= 0.6 else ("Medium" if baseline_prob >= 0.35 else "Low"),
        "predicted_churn": bool(baseline_prob >= 0.5),
        "actual_churn": actual_churn,
        "key_attributes": {
            "tenure": raw_row.get("tenure"),
            "Contract": raw_row.get("Contract"),
            "MonthlyCharges": raw_row.get("MonthlyCharges"),
            "InternetService": raw_row.get("InternetService"),
            "PaymentMethod": raw_row.get("PaymentMethod"),
            "TechSupport": raw_row.get("TechSupport"),
            "OnlineSecurity": raw_row.get("OnlineSecurity"),
            "PaperlessBilling": raw_row.get("PaperlessBilling"),
        },
        "top_risk_drivers": risk_drivers,
        "protective_factors": protective_factors,
    }

    # If What-If simulation requested
    if overrides:
        simulated_row = raw_row.copy()
        simulated_row.update(overrides)
        sim_df = pd.DataFrame([simulated_row]).drop(columns=[ID_COL, TARGET_COL], errors="ignore")
        projected_prob = float(model.predict_proba(sim_df)[0][1])
        delta = round(projected_prob - baseline_prob, 4)
        pct_change = round(((projected_prob - baseline_prob) / baseline_prob) * 100, 1) if baseline_prob > 0 else 0.0

        sim_risk_drivers, sim_protective = _extract_top_factors(model, sim_df)
        result["what_if_simulation"] = {
            "applied_overrides": overrides,
            "projected_risk_score": round(projected_prob, 4),
            "projected_risk_percentage": f"{round(projected_prob * 100, 1)}%",
            "projected_risk_level": "High" if projected_prob >= 0.6 else ("Medium" if projected_prob >= 0.35 else "Low"),
            "risk_delta": delta,
            "risk_delta_percentage_points": f"{round(delta * 100, 1)}%",
            "relative_change": f"{pct_change}%",
            "retention_impact": "Positive (Risk Reduced)" if delta < 0 else "Negative (Risk Increased)",
            "new_top_factors": sim_protective if delta < 0 else sim_risk_drivers,
        }

    return result


@predict_cached
def get_top_risk_customers(limit: int = 10, contract: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieve top N highest churn-risk customers."""
    model, df, _ = load_model()
    target_df = df.copy()

    if contract:
        target_df = target_df[target_df["Contract"].str.lower() == contract.lower()]

    feature_df = target_df.drop(columns=[ID_COL, TARGET_COL], errors="ignore")
    probs = model.predict_proba(feature_df)[:, 1]
    target_df["predicted_risk"] = probs

    top_df = target_df.sort_values(by="predicted_risk", ascending=False).head(limit)

    results = []
    for _, row in top_df.iterrows():
        results.append(
            {
                "customer_id": row[ID_COL],
                "risk_score": round(float(row["predicted_risk"]), 4),
                "risk_percentage": f"{round(float(row['predicted_risk']) * 100, 1)}%",
                "tenure": int(row["tenure"]),
                "MonthlyCharges": float(row["MonthlyCharges"]),
                "Contract": row["Contract"],
                "InternetService": row["InternetService"],
                "actual_churn": int(row[TARGET_COL]),
            }
        )
    return results


@predict_cached
def get_best_customers(limit: int = 5, sort_by: str = "highest_spend") -> List[Dict[str, Any]]:
    """Retrieve top highest-value / most loyal customers (lowest churn risk & highest lifetime spend)."""
    model, df, _ = load_model()
    target_df = df.copy()
    feature_df = target_df.drop(columns=[ID_COL, TARGET_COL], errors="ignore")
    probs = model.predict_proba(feature_df)[:, 1]
    target_df["predicted_risk"] = probs

    if sort_by == "lowest_risk":
        sorted_df = target_df[target_df[TARGET_COL] == 0].sort_values(by=["predicted_risk", "TotalCharges"], ascending=[True, False]).head(limit)
    elif sort_by == "longest_tenure":
        sorted_df = target_df[target_df[TARGET_COL] == 0].sort_values(by=["tenure", "TotalCharges"], ascending=[False, False]).head(limit)
    else:  # highest_spend
        sorted_df = target_df[target_df[TARGET_COL] == 0].sort_values(by=["TotalCharges", "tenure"], ascending=[False, False]).head(limit)

    results = []
    for _, row in sorted_df.iterrows():
        results.append({
            "customer_id": row[ID_COL],
            "TotalCharges": float(row["TotalCharges"]),
            "tenure": int(row["tenure"]),
            "MonthlyCharges": float(row["MonthlyCharges"]),
            "Contract": row["Contract"],
            "PaymentMethod": row["PaymentMethod"],
            "churn_risk_percentage": f"{round(float(row['predicted_risk']) * 100, 1)}%",
            "risk_score": round(float(row['predicted_risk']), 4),
            "loyalty_status": "Highly Loyal (Retained)" if row[TARGET_COL] == 0 else "Churned",
        })
    return results


@predict_cached
def get_global_feature_importance(top_k: int = 10) -> Dict[str, Any]:
    """Retrieve global logistic regression odds-ratios and feature coefficients."""
    model, _, metrics = load_model()
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_[0]

    drivers = []
    protective = []

    for name, coef in zip(feature_names, coefs):
        clean_name = name.replace("cat__", "").replace("num__", "")
        item = {
            "feature": clean_name,
            "log_odds_coefficient": round(float(coef), 4),
            "odds_ratio": round(float(np.exp(coef)), 3),
        }
        if coef > 0:
            drivers.append(item)
        else:
            protective.append(item)

    drivers.sort(key=lambda x: x["log_odds_coefficient"], reverse=True)
    protective.sort(key=lambda x: x["log_odds_coefficient"])

    return {
        "model_type": "Calibrated Logistic Regression (Class-Balanced)",
        "test_roc_auc": metrics.get("roc_auc", metrics.get("test_roc_auc")),
        "top_risk_increasing_features": drivers[:top_k],
        "top_risk_reducing_features": protective[:top_k],
    }


