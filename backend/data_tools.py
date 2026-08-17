"""Restricted Execution Engine & Analytical Tool Suite for Pandas Dataframe.

Allows safe, sandboxed execution of Pandas operations, aggregations, and EDA queries
with strict output verification to prevent LLM hallucinations.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from backend.data_pipeline import get_dataset, ID_COL, TARGET_COL

# Allowed safe built-ins for sandboxed query execution
SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def is_safe_code(code_str: str) -> Tuple[bool, Optional[str]]:
    """Inspect AST to verify code contains no dangerous calls or imports."""
    try:
        tree = ast.parse(code_str)
    except SyntaxError as e:
        return False, f"Syntax Error: {e}"

    for node in ast.walk(tree):
        # Block imports
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "Dynamic imports are prohibited in sandbox."
        # Block dunder / private attribute accesses
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"Access to private attribute '{node.attr}' is prohibited."
        # Block calls to dangerous builtins
        if isinstance(node, ast.Name) and node.id in [
            "eval", "exec", "compile", "open", "input", "globals", "locals", "__import__"
        ]:
            return False, f"Call to '{node.id}' is prohibited."

    return True, None


def run_restricted_pandas(code: str, custom_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Execute safe pandas expressions against the dataset in a sandboxed namespace.
    
    Returns structured results with verification metadata.
    """
    df = custom_df if custom_df is not None else get_dataset()

    # Pre-clean code snippet
    clean_code = code.strip()
    # Remove markdown backticks if present
    if clean_code.startswith("```python"):
        clean_code = clean_code[9:]
    elif clean_code.startswith("```"):
        clean_code = clean_code[3:]
    if clean_code.endswith("```"):
        clean_code = clean_code[:-3]
    clean_code = clean_code.strip()

    is_safe, error_msg = is_safe_code(clean_code)
    if not is_safe:
        return {
            "success": False,
            "error": error_msg,
            "result": None,
            "verified": False,
        }

    # Sandboxed execution namespace
    local_ns: Dict[str, Any] = {
        "df": df.copy(),
        "pd": pd,
        "np": np,
        "result": None,
    }
    global_ns: Dict[str, Any] = {"__builtins__": SAFE_BUILTINS}

    try:
        # Check if single expression or multi-line statements
        lines = [line for line in clean_code.split("\n") if line.strip() and not line.strip().startswith("#")]
        if not lines:
            return {"success": False, "error": "Empty code provided", "result": None, "verified": False}

        # If last line is an expression without assignment, assign to 'result'
        if "=" not in lines[-1] and not lines[-1].startswith("return"):
            lines[-1] = f"result = ({lines[-1]})"
            exec_code = "\n".join(lines)
        else:
            exec_code = clean_code

        exec(exec_code, global_ns, local_ns)
        raw_result = local_ns.get("result")

        # Normalize outputs to serializable JSON format
        json_result, rows_count = _format_output(raw_result)

        # Verification check
        if json_result is None or (isinstance(json_result, list) and len(json_result) == 0):
            return {
                "success": True,
                "result": json_result,
                "rows_computed": 0,
                "is_empty": True,
                "verified": False,
                "warning": "Computation executed but returned empty results.",
            }

        return {
            "success": True,
            "result": json_result,
            "rows_computed": rows_count,
            "is_empty": False,
            "verified": True,
        }

    except Exception as exc:
        return {
            "success": False,
            "error": f"{type(exc).__name__}: {str(exc)}",
            "result": None,
            "verified": False,
        }


def _format_output(val: Any) -> Tuple[Any, int]:
    """Convert pandas/numpy objects into clean JSON-serializable structures."""
    if isinstance(val, pd.DataFrame):
        # Truncate large tables to first 25 rows
        truncated = val.head(25)
        return truncated.to_dict(orient="records"), len(val)
    elif isinstance(val, pd.Series):
        return {str(k): round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in val.items()}, len(val)
    elif isinstance(val, (np.integer, int)):
        return int(val), 1
    elif isinstance(val, (np.floating, float)):
        return round(float(val), 4), 1
    elif isinstance(val, (np.ndarray, list)):
        return list(val)[:50], len(val)
    elif isinstance(val, dict):
        return {str(k): (_format_output(v)[0] if isinstance(v, (pd.Series, pd.DataFrame, np.ndarray)) else v) for k, v in val.items()}, len(val)
    else:
        return str(val), 1


# Structured High-Level EDA & Analytical Tools
def get_column_distribution(column_name: str) -> Dict[str, Any]:
    """Compute exact distribution and churn correlation for a column."""
    df = get_dataset()
    if column_name not in df.columns:
        return {"error": f"Column '{column_name}' not found. Available columns: {list(df.columns)}"}

    total = len(df)
    if column_name in [
        "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaperlessBilling", "PaymentMethod"
    ] or df[column_name].dtype == object or str(df[column_name].dtype).startswith("string"):
        grouped = df.groupby(column_name)[TARGET_COL].agg(
            total_customers="count",
            churned_customers="sum",
            churn_rate="mean"
        ).reset_index()
        grouped["percentage_of_base"] = (grouped["total_customers"] / total * 100).round(2)
        grouped["churn_rate"] = (grouped["churn_rate"] * 100).round(2)
        return {
            "column": column_name,
            "type": "categorical",
            "distribution": grouped.to_dict(orient="records")
        }
    else:
        # Numerical column
        stats = {
            "column": column_name,
            "type": "numerical",
            "overall": {
                "mean": round(float(df[column_name].mean()), 2),
                "median": round(float(df[column_name].median()), 2),
                "std": round(float(df[column_name].std()), 2),
                "min": round(float(df[column_name].min()), 2),
                "max": round(float(df[column_name].max()), 2),
            },
            "by_churn_status": {
                "churned": {
                    "mean": round(float(df[df[TARGET_COL] == 1][column_name].mean()), 2),
                    "median": round(float(df[df[TARGET_COL] == 1][column_name].median()), 2),
                },
                "retained": {
                    "mean": round(float(df[df[TARGET_COL] == 0][column_name].mean()), 2),
                    "median": round(float(df[df[TARGET_COL] == 0][column_name].median()), 2),
                }
            }
        }
        return stats


def get_revenue_risk_trend() -> Dict[str, Any]:
    """Calculate revenue breakdown and financial exposure by churn status and contract type."""
    df = get_dataset()
    total_monthly_revenue = float(df["MonthlyCharges"].sum())
    total_lifetime_revenue = float(df["TotalCharges"].sum())

    churn_revenue = float(df[df[TARGET_COL] == 1]["MonthlyCharges"].sum())
    churn_revenue_pct = round((churn_revenue / total_monthly_revenue) * 100, 2)

    by_contract = df.groupby("Contract").agg(
        total_customers=("customerID", "count"),
        monthly_revenue=("MonthlyCharges", "sum"),
        churned_monthly_revenue=("MonthlyCharges", lambda x: x[df.loc[x.index, TARGET_COL] == 1].sum()),
        churn_rate=(TARGET_COL, "mean")
    ).reset_index()

    by_contract["monthly_revenue"] = by_contract["monthly_revenue"].round(2)
    by_contract["churned_monthly_revenue"] = by_contract["churned_monthly_revenue"].round(2)
    by_contract["churn_rate"] = (by_contract["churn_rate"] * 100).round(2)

    return {
        "total_monthly_revenue": round(total_monthly_revenue, 2),
        "total_lifetime_revenue": round(total_lifetime_revenue, 2),
        "at_risk_monthly_revenue": round(churn_revenue, 2),
        "at_risk_revenue_percentage": f"{churn_revenue_pct}%",
        "contract_breakdown": by_contract.to_dict(orient="records"),
    }
