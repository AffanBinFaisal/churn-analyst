"""LangGraph churn analyst: plan, act, repair, synthesize, critic.

Routing is model-driven. Nodes call the LLM to decide whether tools are needed,
which tools to run, how to repair failures, and how to phrase the answer.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Generator, List, Optional, TypedDict
import contextvars
import json
import os
import queue
import threading

from langgraph.graph import END, StateGraph

from backend.cache import (
    CACHE,
    SEMANTIC_CHAT,
    cache_enabled,
    make_key,
    semantic_cache_enabled,
    semantic_threshold,
)
from backend.embeddings import embed_text
from backend.critic import verify_facts_against_trace
from backend.data_pipeline import get_dataset_metadata
from backend.data_tools import (
    get_bivariate_cross_tab,
    get_clv_distribution_analysis,
    get_column_distribution,
    get_competitive_risk_summary,
    get_customer_cohort_analysis,
    get_feature_correlation_matrix,
    get_outlier_anomaly_detection,
    get_payment_method_risk_analysis,
    get_revenue_risk_trend,
    get_segment_comparison,
    get_senior_citizen_demographic_deepdive,
    get_service_bundling_matrix,
    run_restricted_pandas,
)
from backend.llm_client import is_llm_available, plan_with_llm, synthesize_with_llm
from backend.model_service import (
    get_best_customers,
    get_global_feature_importance,
    get_top_risk_customers,
    predict_churn_risk,
)


class AgentState(TypedDict):
    question: str
    plan_steps: List[str]
    llm_plan: Optional[Dict[str, Any]]
    execution_trace: List[Dict[str, Any]]
    retry_count: int
    repair_context: str
    needs_replan: bool
    candidate_answer: str
    final_answer: str
    critic_report: Dict[str, Any]
    verified: bool
    chart_data: Optional[Dict[str, Any]]


LLM_REQUIRED_ANSWER = (
    "This analyst is model-driven and needs an LLM key to decide whether to call tools. "
    "Set `OPENROUTER_API_KEY` or `GROQ_API_KEY` in `.env` and try again."
)

_event_emitter: contextvars.ContextVar[Optional[Callable[[Dict[str, Any]], None]]] = (
    contextvars.ContextVar("event_emitter", default=None)
)

_NODE_LABELS = {
    "plan": "Planning",
    "execute": "Running tools",
    "verify": "Verifying results",
    "synthesize": "Writing answer",
    "critic": "Fact-checking",
}


def _emit(event: Dict[str, Any]) -> None:
    emitter = _event_emitter.get()
    if emitter:
        emitter(event)


def _serialize_tool_args(args: Dict[str, Any]) -> Dict[str, Any]:
    compact: Dict[str, Any] = {}
    for key, value in (args or {}).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            compact[key] = value
        elif isinstance(value, dict):
            compact[key] = {k: v for k, v in value.items() if isinstance(v, (str, int, float, bool))}
        else:
            compact[key] = str(value)
    return compact


def _invoke_tool(name: str, args: Dict[str, Any]) -> Any:
    args = args or {}
    registry: Dict[str, Callable[[], Any]] = {
        "predict_churn_risk": lambda: predict_churn_risk(
            customer_id=args.get("customer_id"),
            custom_features=args.get("custom_features"),
            overrides=args.get("overrides") or None,
        ),
        "get_top_risk_customers": lambda: get_top_risk_customers(
            limit=int(args.get("limit", 10)),
            contract=args.get("contract"),
        ),
        "get_best_customers": lambda: get_best_customers(
            limit=int(args.get("limit", 5)),
            sort_by=args.get("sort_by", "highest_spend"),
        ),
        "get_global_feature_importance": lambda: get_global_feature_importance(
            top_k=int(args.get("top_k", 10)),
        ),
        "get_revenue_risk_trend": get_revenue_risk_trend,
        "get_customer_cohort_analysis": get_customer_cohort_analysis,
        "get_payment_method_risk_analysis": get_payment_method_risk_analysis,
        "get_senior_citizen_demographic_deepdive": get_senior_citizen_demographic_deepdive,
        "get_service_bundling_matrix": get_service_bundling_matrix,
        "get_clv_distribution_analysis": get_clv_distribution_analysis,
        "get_outlier_anomaly_detection": get_outlier_anomaly_detection,
        "get_competitive_risk_summary": get_competitive_risk_summary,
        "get_segment_comparison": lambda: get_segment_comparison(
            args.get("col_a") or "Contract",
            args.get("col_b"),
        ),
        "get_feature_correlation_matrix": get_feature_correlation_matrix,
        "get_bivariate_cross_tab": lambda: get_bivariate_cross_tab(
            args.get("row_col") or "Contract",
            args.get("col_col") or "InternetService",
        ),
        "get_column_distribution": lambda: get_column_distribution(
            args.get("column") or args.get("column_name") or "Contract",
        ),
        "run_restricted_pandas": lambda: run_restricted_pandas(args.get("code") or ""),
        "get_dataset_metadata": get_dataset_metadata,
        "system_greeting": get_dataset_metadata,
    }
    handler = registry.get(name)
    if handler is None:
        raise ValueError(f"Unknown tool '{name}'.")
    return handler()


def _chart_from_result(tool_name: str, result: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(result, dict) and not isinstance(result, list):
        return None

    if tool_name.startswith("predict_churn_risk") and isinstance(result, dict):
        sim = result.get("what_if_simulation") or {}
        if sim:
            return {
                "type": "bar",
                "title": f"Risk comparison — {result.get('customer_id')}",
                "labels": ["Baseline", "Projected"],
                "data": [
                    round(float(result.get("risk_score", 0)) * 100, 1),
                    round(float(sim.get("projected_risk_score", 0)) * 100, 1),
                ],
                "unit": "%",
            }
        if result.get("is_new_customer"):
            return {
                "type": "bar",
                "title": "New customer churn risk",
                "labels": ["Predicted risk"],
                "data": [round(float(result.get("risk_score", 0)) * 100, 1)],
                "unit": "%",
            }
        return None

    if tool_name == "get_top_risk_customers" and isinstance(result, list):
        rows = result[:5]
        return {
            "type": "bar",
            "title": "Top high-risk customers",
            "labels": [r.get("customer_id") for r in rows],
            "data": [round(float(r.get("risk_score", 0)) * 100, 1) for r in rows],
            "unit": "%",
        }

    if tool_name == "get_best_customers" and isinstance(result, list):
        return {
            "type": "bar",
            "title": "Highest lifetime spend",
            "labels": [r.get("customer_id") for r in result],
            "data": [float(r.get("TotalCharges", 0)) for r in result],
            "unit": "$",
        }

    table_specs = [
        ("get_customer_cohort_analysis", "cohorts", "tenure_cohort", "churn_rate", "Tenure cohort churn rate", "%"),
        ("get_column_distribution", "distribution", None, "churn_rate", None, "%"),
        ("get_payment_method_risk_analysis", "methods", "PaymentMethod", "churn_rate", "Churn by payment method", "%"),
        ("get_senior_citizen_demographic_deepdive", "demographics", "label", "churn_rate", "Senior vs non-senior churn", "%"),
        ("get_service_bundling_matrix", "addon_tiers", "addon_count", "churn_rate", "Churn by addon count", "%"),
        ("get_clv_distribution_analysis", "clv_tiers", "clv_tier", "churn_rate", "Churn by CLV tier", "%"),
        ("get_segment_comparison", "comparison_table", None, "churn_rate", "Segment churn rate", "%"),
        ("get_revenue_risk_trend", "contract_breakdown", "Contract", "churned_monthly_revenue", "Monthly revenue at risk", "$"),
        ("get_global_feature_importance", "top_risk_increasing_features", "feature", "log_odds_coefficient", "Top risk drivers", "coeff"),
    ]
    if not isinstance(result, dict):
        return None
    for name, key, label_key, data_key, title, unit in table_specs:
        if tool_name != name:
            continue
        rows = result.get(key) or []
        if not rows:
            return None
        resolved_label = label_key or next((k for k in rows[0].keys() if k not in {data_key, "churn_rate"}), list(rows[0].keys())[0])
        chart_title = title or f"Churn rate by {result.get('column', resolved_label)}"
        if name == "get_column_distribution" and result.get("type") != "categorical":
            return None
        if name == "get_revenue_risk_trend":
            return {
                "type": "pie",
                "title": chart_title,
                "labels": [str(r.get(resolved_label)) for r in rows],
                "data": [float(r.get(data_key, 0)) for r in rows],
                "unit": unit,
            }
        return {
            "type": "bar",
            "title": chart_title,
            "labels": [str(r.get(resolved_label)) for r in rows[:8]],
            "data": [float(r.get(data_key, 0)) for r in rows[:8]],
            "unit": unit,
        }
    return None


def plan_node(state: AgentState) -> Dict[str, Any]:
    """LLM decides relevance, whether tools are needed, and which to call."""
    _emit({"type": "node_start", "node": "plan", "label": _NODE_LABELS["plan"],
           "message": "Analyzing your question and deciding which tools to use…"})
    question = (state.get("question") or "").strip()
    repair = state.get("repair_context") or None

    if not is_llm_available():
        _emit({"type": "node_done", "node": "plan", "status": "error",
               "message": "LLM key is not configured"})
        return {
            "llm_plan": {"needs_tools": False, "tool_calls": [], "direct_answer": LLM_REQUIRED_ANSWER},
            "plan_steps": ["1. Planner unavailable — LLM key is not configured"],
            "candidate_answer": LLM_REQUIRED_ANSWER,
            "needs_replan": False,
        }

    plan = plan_with_llm(question, repair_context=repair)
    if not plan:
        fallback = (
            "I could not build a plan for this question. Please rephrase, or ask "
            "about churn risk, contracts, tenure, or a customer ID in this dataset."
        )
        _emit({"type": "node_done", "node": "plan", "status": "error",
               "message": "Planner returned an unusable response"})
        return {
            "llm_plan": {"needs_tools": False, "tool_calls": [], "direct_answer": fallback},
            "plan_steps": ["1. Planner returned an unusable response"],
            "candidate_answer": fallback,
            "needs_replan": False,
        }

    steps = list(plan.get("plan_steps") or [])
    reasoning = plan.get("reasoning")
    if reasoning and reasoning not in steps:
        steps = [f"Reasoning: {reasoning}"] + steps

    tool_calls = plan.get("tool_calls") or []
    _emit({
        "type": "plan",
        "plan_steps": steps,
        "needs_tools": bool(plan.get("needs_tools")),
        "tool_count": len(tool_calls),
        "tools": [c.get("tool") for c in tool_calls if c.get("tool")],
    })
    _emit({"type": "node_done", "node": "plan", "status": "done",
           "message": f"Plan ready — {len(tool_calls)} tool(s) selected" if tool_calls else "Plan ready — answering directly"})

    return {
        "llm_plan": plan,
        "plan_steps": steps,
        "candidate_answer": plan.get("direct_answer") or "",
        "needs_replan": False,
        "execution_trace": [],
        "chart_data": None,
    }


def execute_node(state: AgentState) -> Dict[str, Any]:
    """Run only the tools the planner selected."""
    plan = state.get("llm_plan") or {}
    tool_calls = plan.get("tool_calls") or []
    if not plan.get("needs_tools") or not tool_calls:
        return {"execution_trace": [], "chart_data": None}

    _emit({"type": "node_start", "node": "execute", "label": _NODE_LABELS["execute"],
           "message": f"Running {len(tool_calls)} analysis tool(s)…"})

    trace: List[Dict[str, Any]] = []
    chart_data = None
    for call in tool_calls:
        name = (call or {}).get("tool")
        args = (call or {}).get("args") or {}
        if not name:
            continue
        display_name = name
        if name == "predict_churn_risk" and args.get("overrides"):
            display_name = "predict_churn_risk (what-if)"
        _emit({"type": "tool_start", "tool": display_name, "args": _serialize_tool_args(args)})
        try:
            raw = _invoke_tool(name, args)
            if isinstance(raw, dict) and raw.get("error") and name != "run_restricted_pandas":
                raise ValueError(str(raw.get("error")))
            if name == "run_restricted_pandas" and isinstance(raw, dict):
                success = bool(raw.get("success", False))
                result = raw.get("result")
                error = raw.get("error")
            else:
                success = True
                result = raw
                error = None
            trace.append({
                "tool": display_name,
                "input": args,
                "result": result,
                "error": error,
                "success": success and result is not None,
            })
            if chart_data is None and success:
                chart_data = _chart_from_result(display_name, result)
            _emit({"type": "tool_done", "tool": display_name, "success": success and result is not None,
                   "error": error, "has_chart": chart_data is not None})
        except Exception as exc:
            trace.append({
                "tool": name,
                "input": args,
                "result": None,
                "error": str(exc),
                "success": False,
            })
            _emit({"type": "tool_done", "tool": display_name, "success": False, "error": str(exc)})

    _emit({"type": "node_done", "node": "execute", "status": "done",
           "message": f"Completed {len(trace)} tool run(s)"})
    return {"execution_trace": trace, "chart_data": chart_data}


def verify_node(state: AgentState) -> Dict[str, Any]:
    """If tools failed, send the error back to the planner instead of guessing."""
    _emit({"type": "node_start", "node": "verify", "label": _NODE_LABELS["verify"],
           "message": "Checking tool outputs for errors…"})
    plan = state.get("llm_plan") or {}
    if not plan.get("needs_tools"):
        _emit({"type": "node_done", "node": "verify", "status": "done", "message": "No tools to verify"})
        return {"needs_replan": False}

    trace = state.get("execution_trace") or []
    retry_count = int(state.get("retry_count") or 0)
    failures = [step for step in trace if not step.get("success")]

    if failures and retry_count < 2:
        compact = [
            {"tool": step.get("tool"), "error": step.get("error"), "input": step.get("input")}
            for step in failures
        ]
        _emit({"type": "retry", "attempt": retry_count + 1, "failures": compact,
               "message": f"Retrying plan (attempt {retry_count + 1}) after {len(failures)} failure(s)…"})
        _emit({"type": "node_done", "node": "verify", "status": "retry",
               "message": f"Re-planning after {len(failures)} failure(s)"})
        return {
            "needs_replan": True,
            "retry_count": retry_count + 1,
            "repair_context": (
                f"Failed tools: {compact}. Original question: {state.get('question')}"
            ),
        }

    if failures:
        _emit({"type": "node_done", "node": "verify", "status": "warn",
               "message": f"{len(failures)} tool(s) failed — proceeding with available data"})
    else:
        _emit({"type": "node_done", "node": "verify", "status": "done", "message": "All tools succeeded"})
    return {"needs_replan": False, "repair_context": ""}


def synthesize_node(state: AgentState) -> Dict[str, Any]:
    """LLM writes the answer from the planner's direct reply or the tool trace."""
    _emit({"type": "node_start", "node": "synthesize", "label": _NODE_LABELS["synthesize"],
           "message": "Drafting narrative answer from results…"})
    question = state.get("question") or ""
    plan = state.get("llm_plan") or {}
    trace = state.get("execution_trace") or []
    direct = plan.get("direct_answer") or state.get("candidate_answer") or None

    answer = synthesize_with_llm(
        question,
        trace,
        state.get("plan_steps") or [],
        direct_answer=direct if not trace else None,
    )
    if answer:
        _emit({"type": "node_done", "node": "synthesize", "status": "done",
               "message": "Answer draft complete"})
        return {"candidate_answer": answer}

    if direct:
        _emit({"type": "node_done", "node": "synthesize", "status": "done",
               "message": "Using direct planner answer"})
        return {"candidate_answer": str(direct)}
    if not trace:
        _emit({"type": "node_done", "node": "synthesize", "status": "done",
               "message": "Fallback response generated"})
        return {
            "candidate_answer": (
                "I only analyse this telecom churn dataset. Ask about customer risk, "
                "contracts, tenure, revenue, or a what-if on a customer ID."
            )
        }
    _emit({"type": "node_done", "node": "synthesize", "status": "warn",
           "message": "Could not draft narrative — see execution trace"})
    return {
        "candidate_answer": (
            "Tools ran but I could not draft a narrative. Open the execution trace for the raw results."
        )
    }


def critic_node(state: AgentState) -> Dict[str, Any]:
    _emit({"type": "node_start", "node": "critic", "label": _NODE_LABELS["critic"],
           "message": "Verifying numeric claims against tool outputs…"})
    candidate = state.get("candidate_answer") or ""
    trace = state.get("execution_trace") or []
    report = verify_facts_against_trace(candidate, trace)
    passed = bool(report.get("passed", True))
    _emit({
        "type": "critic",
        "passed": passed,
        "verdict": report.get("critic_verdict") or report.get("verdict") or "",
    })
    _emit({"type": "node_done", "node": "critic", "status": "done" if passed else "warn",
           "message": "Fact check passed" if passed else "Fact check flagged issues"})
    return {
        "final_answer": candidate,
        "critic_report": report,
        "verified": passed,
    }


def route_after_plan(state: AgentState) -> str:
    plan = state.get("llm_plan") or {}
    if plan.get("needs_tools") and plan.get("tool_calls"):
        return "execute"
    return "synthesize"


def route_after_verify(state: AgentState) -> str:
    if state.get("needs_replan"):
        return "plan"
    return "synthesize"


def build_agent_graph():
    builder = StateGraph(AgentState)
    builder.add_node("plan", plan_node)
    builder.add_node("execute", execute_node)
    builder.add_node("verify", verify_node)
    builder.add_node("synthesize", synthesize_node)
    builder.add_node("critic", critic_node)

    builder.set_entry_point("plan")
    builder.add_conditional_edges("plan", route_after_plan, {"execute": "execute", "synthesize": "synthesize"})
    builder.add_edge("execute", "verify")
    builder.add_conditional_edges("verify", route_after_verify, {"plan": "plan", "synthesize": "synthesize"})
    builder.add_edge("synthesize", "critic")
    builder.add_edge("critic", END)
    return builder.compile()


_AGENT_GRAPH = None


def get_agent():
    global _AGENT_GRAPH
    if _AGENT_GRAPH is None:
        _AGENT_GRAPH = build_agent_graph()
    return _AGENT_GRAPH


def _try_cache_lookup(question: str) -> Optional[Dict[str, Any]]:
    normalized = (question or "").strip()
    cache_key = make_key("chat", normalized.lower())

    if cache_enabled():
        hit, cached = CACHE.get(cache_key)
        if hit and isinstance(cached, dict):
            cached = dict(cached)
            cached["cached"] = True
            cached["cache_match"] = "exact"
            cached["cache_similarity"] = 1.0
            return cached

        if semantic_cache_enabled():
            vector = embed_text(normalized)
            if vector is not None:
                sem_hit, sem_value, meta = SEMANTIC_CHAT.lookup(
                    normalized, vector, semantic_threshold()
                )
                if sem_hit and isinstance(sem_value, dict):
                    sem_value = dict(sem_value)
                    sem_value["cached"] = True
                    sem_value["cache_match"] = "semantic"
                    sem_value["cache_similarity"] = meta.get("similarity")
                    sem_value["matched_question"] = meta.get("matched_question")
                    return sem_value
    return None


def _store_cache(question: str, result: Dict[str, Any]) -> None:
    normalized = (question or "").strip()
    cache_key = make_key("chat", normalized.lower())
    ttl = int(os.getenv("CACHE_TTL_CHAT", "300") or 300)
    if cache_enabled() and result.get("answer"):
        CACHE.set(cache_key, result, ttl)
        if semantic_cache_enabled():
            vector = embed_text(normalized)
            if vector is not None:
                SEMANTIC_CHAT.add(normalized, vector, result, ttl)


def _build_result(question: str, final_state: Dict[str, Any]) -> Dict[str, Any]:
    plan = final_state.get("llm_plan") or {}
    trace = final_state.get("execution_trace") or []
    return {
        "question": question,
        "answer": final_state.get("final_answer") or "",
        "plan_steps": final_state.get("plan_steps") or [],
        "execution_trace": trace,
        "critic_report": final_state.get("critic_report") or {},
        "verified": bool(final_state.get("verified")),
        "chart_data": final_state.get("chart_data"),
        "tools_used": [step.get("tool") for step in trace if step.get("tool")],
        "needs_tools": bool(plan.get("needs_tools") and trace),
        "cached": False,
        "cache_match": None,
        "cache_similarity": None,
    }


def _initial_state(question: str) -> AgentState:
    return {
        "question": question,
        "plan_steps": [],
        "llm_plan": None,
        "execution_trace": [],
        "retry_count": 0,
        "repair_context": "",
        "needs_replan": False,
        "candidate_answer": "",
        "final_answer": "",
        "critic_report": {},
        "verified": False,
        "chart_data": None,
    }


def _run_graph(question: str, event_queue: Optional[queue.Queue] = None) -> Dict[str, Any]:
    def emit(event: Dict[str, Any]) -> None:
        if event_queue is not None:
            event_queue.put(event)

    token = _event_emitter.set(emit)
    try:
        graph = get_agent()
        final_state: Dict[str, Any] = dict(_initial_state(question))
        for update in graph.stream(final_state, stream_mode="updates"):
            for _node_name, state_update in update.items():
                final_state.update(state_update)
        return _build_result(question, final_state)
    finally:
        _event_emitter.reset(token)


def run_agent_query(question: str) -> Dict[str, Any]:
    cached = _try_cache_lookup(question)
    if cached:
        return cached

    result = _run_graph(question)
    _store_cache(question, result)
    return result


def stream_agent_query(question: str) -> Generator[str, None, None]:
    """Yield Server-Sent Events for real-time agent progress."""

    def sse(payload: Dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, default=str)}\n\n"

    event_queue: queue.Queue = queue.Queue()
    result_holder: Dict[str, Any] = {}
    error_holder: List[str] = []

    def worker() -> None:
        try:
            event_queue.put({"type": "status", "message": "Checking response cache…"})
            cached = _try_cache_lookup(question)
            if cached:
                event_queue.put({
                    "type": "cache_hit",
                    "cache_match": cached.get("cache_match"),
                    "cache_similarity": cached.get("cache_similarity"),
                    "matched_question": cached.get("matched_question"),
                    "message": (
                        f"Served from {'semantic' if cached.get('cache_match') == 'semantic' else 'exact'} cache"
                    ),
                })
                result_holder["result"] = cached
                return

            event_queue.put({"type": "status", "message": "Starting agent pipeline…"})
            result = _run_graph(question, event_queue=event_queue)
            _store_cache(question, result)
            result_holder["result"] = result
        except Exception as exc:
            error_holder.append(str(exc))
        finally:
            event_queue.put({"type": "_finished"})

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    while True:
        try:
            event = event_queue.get(timeout=0.05)
        except queue.Empty:
            if not thread.is_alive() and event_queue.empty():
                break
            continue

        if event.get("type") == "_finished":
            break
        yield sse(event)

    if error_holder:
        yield sse({
            "type": "error",
            "message": error_holder[0],
        })
        yield sse({
            "type": "done",
            "question": question,
            "answer": f"An unexpected error occurred while processing: {error_holder[0]}",
            "plan_steps": ["Error encountered during planning"],
            "execution_trace": [{"error": error_holder[0], "success": False}],
            "critic_report": {"passed": False, "verdict": "Execution Error"},
            "verified": False,
            "chart_data": None,
            "tools_used": [],
            "needs_tools": False,
            "cached": False,
            "cache_match": None,
            "cache_similarity": None,
        })
        return

    result = result_holder.get("result")
    if result:
        yield sse({"type": "done", **result})
