"""FastAPI Application Server for Autonomous Churn Analyst.

Exposes REST endpoints for model inference, what-if simulations,
cohort analytics, dataset exploration, and the LangGraph multi-step agent.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()

from backend.agent import run_agent_query
from backend.data_pipeline import get_dataset, get_dataset_metadata
from backend.data_tools import (
    get_bivariate_cross_tab,
    get_column_distribution,
    get_customer_cohort_analysis,
    get_feature_correlation_matrix,
    get_revenue_risk_trend,
    get_segment_comparison,
    run_restricted_pandas,
)
from backend.model_service import (
    get_best_customers,
    get_global_feature_importance,
    get_top_risk_customers,
    load_model,
    predict_churn_risk,
)

app = FastAPI(
    title="Autonomous Data Analyst API",
    description="Backend API for customer churn analysis, what-if simulation, and verified LangGraph agent.",
    version="1.0.0",
)

# Enable CORS for React frontend (localhost:5173 / localhost:3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request & Response Schemas
class ChatRequest(BaseModel):
    message: str = Field(..., example="Which customers are most likely to churn?")


class CustomerPredictRequest(BaseModel):
    customer_id: str = Field(..., example="7590-VHVEG")


class WhatIfRequest(BaseModel):
    customer_id: str = Field(..., example="7590-VHVEG")
    overrides: Dict[str, Any] = Field(
        ..., example={"Contract": "Two year", "TechSupport": "Yes"}
    )


class HypotheticalCustomerRequest(BaseModel):
    features: Dict[str, Any] = Field(...)


class QueryCodeRequest(BaseModel):
    code: str = Field(..., example="df.groupby('Contract')['Churn'].mean()")


# Endpoints
@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {"status": "ok", "service": "Autonomous Data Analyst Backend", "version": "1.0.0"}


@app.get("/api/dataset/summary")
def dataset_summary() -> Dict[str, Any]:
    return get_dataset_metadata()


@app.get("/api/dataset/distribution/{column_name}")
def dataset_distribution(column_name: str) -> Dict[str, Any]:
    return get_column_distribution(column_name)


@app.get("/api/model/metrics")
def model_metrics() -> Dict[str, Any]:
    _, _, metrics = load_model()
    return metrics


@app.get("/api/customers/top-risk")
def top_risk_customers(limit: int = 10, contract: Optional[str] = None) -> List[Dict[str, Any]]:
    return get_top_risk_customers(limit=limit, contract=contract)


@app.get("/api/customers/best")
def best_customers(limit: int = 5, sort_by: str = "highest_spend") -> List[Dict[str, Any]]:
    return get_best_customers(limit=limit, sort_by=sort_by)


@app.get("/api/analysis/cohorts")
def cohort_analysis() -> Dict[str, Any]:
    return get_customer_cohort_analysis()


@app.get("/api/analysis/importance")
def global_feature_importance(top_k: int = 10) -> Dict[str, Any]:
    return get_global_feature_importance(top_k=top_k)


@app.get("/api/analysis/correlations")
def feature_correlations() -> Dict[str, Any]:
    return get_feature_correlation_matrix()


@app.get("/api/analysis/revenue-risk")
def revenue_risk_analysis() -> Dict[str, Any]:
    return get_revenue_risk_trend()


@app.get("/api/analysis/segment-comparison")
def segment_comparison(col_a: str = "Contract", col_b: Optional[str] = None) -> Dict[str, Any]:
    return get_segment_comparison(col_a, col_b)


@app.post("/api/predict/customer")
def predict_customer(req: CustomerPredictRequest) -> Dict[str, Any]:
    try:
        return predict_churn_risk(customer_id=req.customer_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict/whatif")
def predict_what_if(req: WhatIfRequest) -> Dict[str, Any]:
    try:
        return predict_churn_risk(customer_id=req.customer_id, overrides=req.overrides)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict/hypothetical")
def predict_hypothetical(req: HypotheticalCustomerRequest) -> Dict[str, Any]:
    try:
        return predict_churn_risk(custom_features=req.features)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/data/sandbox-query")
def run_sandbox_query(req: QueryCodeRequest) -> Dict[str, Any]:
    return run_restricted_pandas(req.code)


@app.post("/api/chat")
def chat_agent(req: ChatRequest) -> Dict[str, Any]:
    try:
        return run_agent_query(req.message)
    except Exception as exc:
        return {
            "question": req.message,
            "answer": f"An unexpected error occurred while processing: {str(exc)}",
            "plan_steps": ["Error encountered during planning"],
            "execution_trace": [{"error": str(exc), "success": False}],
            "critic_report": {"passed": False, "verdict": "Execution Error"},
            "verified": False,
            "chart_data": None,
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.api:app", host="0.0.0.0", port=8000, reload=True)
