"""FastAPI Application Server for Autonomous Churn Analyst.

Exposes REST endpoints for model inference, what-if simulations,
cohort analytics, dataset exploration, and the LangGraph multi-step agent.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

from backend.agent import run_agent_query, stream_agent_query
from backend.cache import CACHE, clear_all_caches
from backend.rate_limit import RateLimitMiddleware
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

# CORS: wildcard cannot be combined with credentials in browsers.
_cors = os.getenv("CORS_ORIGINS", "*")
_origins = [o.strip() for o in _cors.split(",") if o.strip()] or ["*"]
_wildcard = "*" in _origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _wildcard else _origins,
    allow_credentials=not _wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RateLimitMiddleware)

_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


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


def _cache_headers(response: Response, max_age: int = 60) -> None:
    response.headers["Cache-Control"] = f"public, max-age={max_age}"


@app.get("/health")
def health_check() -> Dict[str, Any]:
    from backend.llm_client import is_llm_available
    return {
        "status": "ok",
        "service": "Autonomous Data Analyst Backend",
        "version": "1.0.0",
        "llm_configured": is_llm_available(),
        "rate_limits": {
            "chat": os.getenv("RATE_LIMIT_CHAT", "12/minute"),
            "predict": os.getenv("RATE_LIMIT_PREDICT", "30/minute"),
            "default_api": os.getenv("RATE_LIMIT_DEFAULT", "120/minute"),
        },
        "cache": CACHE.stats(),
    }


@app.get("/api/cache/stats")
def cache_stats() -> Dict[str, Any]:
    return CACHE.stats()


@app.post("/api/cache/clear")
def cache_clear() -> Dict[str, Any]:
    clear_all_caches()
    return {"status": "cleared", "cache": CACHE.stats()}


@app.get("/api/dataset/summary")
def dataset_summary(response: Response) -> Dict[str, Any]:
    _cache_headers(response, 120)
    return get_dataset_metadata()


@app.get("/api/dataset/distribution/{column_name}")
def dataset_distribution(column_name: str, response: Response) -> Dict[str, Any]:
    _cache_headers(response, 120)
    return get_column_distribution(column_name)


@app.get("/api/model/metrics")
def model_metrics(response: Response) -> Dict[str, Any]:
    _cache_headers(response, 300)
    _, _, metrics = load_model()
    return metrics


@app.get("/api/customers/top-risk")
def top_risk_customers(response: Response, limit: int = 10, contract: Optional[str] = None) -> List[Dict[str, Any]]:
    _cache_headers(response, 60)
    return get_top_risk_customers(limit=limit, contract=contract)


@app.get("/api/customers/best")
def best_customers(response: Response, limit: int = 5, sort_by: str = "highest_spend") -> List[Dict[str, Any]]:
    _cache_headers(response, 60)
    return get_best_customers(limit=limit, sort_by=sort_by)


@app.get("/api/analysis/cohorts")
def cohort_analysis(response: Response) -> Dict[str, Any]:
    _cache_headers(response, 120)
    return get_customer_cohort_analysis()


@app.get("/api/analysis/importance")
def global_feature_importance(response: Response, top_k: int = 10) -> Dict[str, Any]:
    _cache_headers(response, 120)
    return get_global_feature_importance(top_k=top_k)


@app.get("/api/analysis/correlations")
def feature_correlations(response: Response) -> Dict[str, Any]:
    _cache_headers(response, 120)
    return get_feature_correlation_matrix()


@app.get("/api/analysis/revenue-risk")
def revenue_risk_analysis(response: Response) -> Dict[str, Any]:
    _cache_headers(response, 120)
    return get_revenue_risk_trend()


@app.get("/api/analysis/segment-comparison")
def segment_comparison(response: Response, col_a: str = "Contract", col_b: Optional[str] = None) -> Dict[str, Any]:
    _cache_headers(response, 120)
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
        if not req.features:
            raise HTTPException(status_code=400, detail="features is required for a new customer score.")
        return predict_churn_risk(custom_features=req.features)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/data/sandbox-query")
def run_sandbox_query(req: QueryCodeRequest) -> Dict[str, Any]:
    return run_restricted_pandas(req.code)


@app.post("/api/chat/stream")
def chat_agent_stream(req: ChatRequest) -> StreamingResponse:
    try:
        return StreamingResponse(
            stream_agent_query(req.message),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as exc:
        def _error_stream():
            import json
            payload = {
                "type": "done",
                "question": req.message,
                "answer": f"An unexpected error occurred while processing: {str(exc)}",
                "plan_steps": ["Error encountered during planning"],
                "execution_trace": [{"error": str(exc), "success": False}],
                "critic_report": {"passed": False, "verdict": "Execution Error"},
                "verified": False,
                "chart_data": None,
                "tools_used": [],
                "needs_tools": False,
                "cached": False,
                "cache_match": None,
                "cache_similarity": None,
            }
            yield f"data: {json.dumps(payload)}\n\n"

        return StreamingResponse(
            _error_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )


@app.post("/api/chat")
def chat_agent(req: ChatRequest, response: Response) -> Dict[str, Any]:
    try:
        result = run_agent_query(req.message)
        if result.get("cached"):
            match = result.get("cache_match") or "exact"
            response.headers["X-Cache"] = f"HIT-{match.upper()}"
            if result.get("cache_similarity") is not None:
                response.headers["X-Cache-Similarity"] = str(result["cache_similarity"])
            response.headers["Cache-Control"] = "private, max-age=60"
        else:
            response.headers["X-Cache"] = "MISS"
        return result
    except Exception as exc:
        return {
            "question": req.message,
            "answer": f"An unexpected error occurred while processing: {str(exc)}",
            "plan_steps": ["Error encountered during planning"],
            "execution_trace": [{"error": str(exc), "success": False}],
            "critic_report": {"passed": False, "verdict": "Execution Error"},
            "verified": False,
            "chart_data": None,
            "tools_used": [],
            "needs_tools": False,
            "cached": False,
            "cache_match": None,
            "cache_similarity": None,
        }


def _mount_frontend() -> None:
    """Serve the Vite build from the same origin when frontend/dist exists."""
    index = _FRONTEND_DIST / "index.html"
    if not index.exists():
        return

    assets = _FRONTEND_DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="frontend-assets")

    @app.get("/")
    def frontend_index() -> FileResponse:
        return FileResponse(index)

    @app.get("/{full_path:path}")
    def frontend_spa(full_path: str) -> FileResponse:
        reserved = ("api/", "health", "docs", "redoc", "openapi.json")
        if full_path.startswith(reserved) or full_path in {"docs", "redoc", "openapi.json", "health"}:
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (_FRONTEND_DIST / full_path).resolve()
        dist_root = _FRONTEND_DIST.resolve()
        if candidate.is_file() and str(candidate).startswith(str(dist_root)):
            return FileResponse(candidate)
        return FileResponse(index)


_mount_frontend()


@app.on_event("startup")
def _warmup() -> None:
    get_dataset()
    load_model()


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("backend.api:app", host="0.0.0.0", port=port, reload=True)
