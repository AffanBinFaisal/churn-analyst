"""Data Pipeline & Cleaning Module for Telecom Churn Dataset.

Handles schema normalization, type conversions, missing/whitespace value imputation,
and metadata extraction.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np

from backend.cache import analytics_cached

DATA_PATH = Path(__file__).resolve().parent.parent / "notebook" / "data.csv"

# Complete feature list
CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERICAL_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_COLS = ["SeniorCitizen"]
ID_COL = "customerID"
TARGET_COL = "Churn"


def load_raw_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load raw dataset from disk."""
    csv_path = path or DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {csv_path}")
    return pd.read_csv(csv_path)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize the raw customer churn dataframe.
    
    Data Quality Issues Addressed:
    1. TotalCharges stored as string containing blank whitespace ' ' for tenure=0 customers.
    2. Missing TotalCharges imputed accurately via (tenure * MonthlyCharges) or median.
    3. Type casting for numerical fields (tenure, MonthlyCharges, TotalCharges, SeniorCitizen).
    4. Categorical normalization (strip strings, handle nulls/unknowns).
    5. Target column 'Churn' mapped cleanly to binary integer (1=Yes, 0=No).
    """
    cleaned = df.copy()

    # 1. TotalCharges: convert whitespace / non-numeric to NaN then numeric
    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(
            cleaned["TotalCharges"].astype(str).str.strip(), errors="coerce"
        )
        # For new customers with tenure == 0, TotalCharges is mathematically 0.0 or 1 * MonthlyCharges
        mask_zero_tenure = cleaned["tenure"] == 0
        cleaned.loc[mask_zero_tenure & cleaned["TotalCharges"].isna(), "TotalCharges"] = 0.0
        # For any remaining NaNs, impute using tenure * MonthlyCharges or median
        cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(
            cleaned["tenure"] * cleaned["MonthlyCharges"]
        ).fillna(cleaned["TotalCharges"].median())

    # 2. MonthlyCharges & tenure
    if "MonthlyCharges" in cleaned.columns:
        cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce").fillna(
            cleaned["MonthlyCharges"].median()
        )
    if "tenure" in cleaned.columns:
        cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce").fillna(0).astype(int)

    # 3. SeniorCitizen binary integer
    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = (
            pd.to_numeric(cleaned["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
        )

    # 4. Target column normalization
    if TARGET_COL in cleaned.columns:
        cleaned[TARGET_COL] = (
            cleaned[TARGET_COL].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0}).fillna(0).astype(int)
        )

    # 5. Clean and strip categorical columns
    for col in CATEGORICAL_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()
            # Replace empty strings or nan with 'Unknown'
            cleaned[col] = cleaned[col].replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"}).fillna("Unknown")

    return cleaned


_CACHED_CLEAN: Optional[pd.DataFrame] = None


def get_dataset(*, copy: bool = False) -> pd.DataFrame:
    """Return the cleaned dataset. Cached in memory after first load.

    Pass copy=True if the caller will mutate the frame.
    """
    global _CACHED_CLEAN
    if _CACHED_CLEAN is None:
        _CACHED_CLEAN = clean_dataset(load_raw_data())
    return _CACHED_CLEAN.copy() if copy else _CACHED_CLEAN


@analytics_cached
def get_dataset_metadata() -> Dict[str, Any]:
    """Retrieve summary statistics and column schema metadata for EDA and Agent reasoning."""
    df = get_dataset()
    total_rows = len(df)
    churn_count = int(df[TARGET_COL].sum()) if TARGET_COL in df.columns else 0
    churn_rate = round(churn_count / total_rows, 4) if total_rows > 0 else 0.0

    numeric_summary = {}
    for col in NUMERICAL_COLS:
        if col in df.columns:
            numeric_summary[col] = {
                "mean": round(float(df[col].mean()), 2),
                "median": round(float(df[col].median()), 2),
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
                "std": round(float(df[col].std()), 2),
            }

    categorical_summary = {}
    for col in CATEGORICAL_COLS + BINARY_COLS:
        if col in df.columns:
            val_counts = df[col].value_counts().to_dict()
            # calculate churn rate per category if target is available
            churn_by_cat = {}
            if TARGET_COL in df.columns:
                grouped = df.groupby(col)[TARGET_COL].agg(["count", "mean"]).to_dict("index")
                for cat_val, stats in grouped.items():
                    churn_by_cat[str(cat_val)] = {
                        "count": int(stats["count"]),
                        "churn_rate": round(float(stats["mean"]), 4),
                    }
            categorical_summary[col] = {
                "unique_values": list(val_counts.keys()),
                "counts": {str(k): int(v) for k, v in val_counts.items()},
                "churn_breakdown": churn_by_cat,
            }

    return {
        "total_records": total_rows,
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "target": TARGET_COL,
        "total_churned": churn_count,
        "churn_rate": churn_rate,
        "numerical_stats": numeric_summary,
        "categorical_stats": categorical_summary,
    }
