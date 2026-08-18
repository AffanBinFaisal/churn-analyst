"""LLM client for OpenRouter and Groq.

The planner, synthesizer, and repair loop are all model-driven.
No keyword routing lives here — the model decides relevance and tool use.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

TOOLS_SPEC = """
You may call zero or more of these tools. Call a tool only when its output is
required to answer the question. Never call a tool "just in case".

1. predict_churn_risk
   args:
     - customer_id (string, optional): existing dataset ID such as "7590-VHVEG"
     - custom_features (object, optional): profile for a NEW customer with no ID
     - overrides (object, optional): what-if changes on an existing customer
   Use customer_id for someone already in the dataset.
   If the user describes a prospective / new customer and does not give an ID,
   do NOT invent an ID. Pass custom_features instead, e.g.
   {"Contract": "Month-to-month", "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check", "TechSupport": "No",
    "OnlineSecurity": "No", "MonthlyCharges": 70, "tenure": 0}.
   Valid feature/override keys: Contract, TechSupport, OnlineSecurity,
   PaymentMethod, InternetService, PaperlessBilling, MonthlyCharges, tenure,
   gender, SeniorCitizen, Partner, Dependents, PhoneService, MultipleLines.

2. get_top_risk_customers
   args: limit (int, default 10)

3. get_best_customers
   args: limit (int, default 5), sort_by ("highest_spend"|"lowest_risk"|"longest_tenure")

4. get_global_feature_importance
   args: top_k (int, default 10)

5. get_revenue_risk_trend
   args: {}

6. get_customer_cohort_analysis
   args: {}

7. get_payment_method_risk_analysis
   args: {}

8. get_senior_citizen_demographic_deepdive
   args: {}

9. get_service_bundling_matrix
   args: {}

10. get_clv_distribution_analysis
    args: {}

11. get_outlier_anomaly_detection
    args: {}

12. get_competitive_risk_summary
    args: {}

13. get_segment_comparison
    args: col_a (string), col_b (string, optional)

14. get_feature_correlation_matrix
    args: {}

15. get_bivariate_cross_tab
    args: row_col (string), col_col (string)

16. get_column_distribution
    args: column (string) — one of Contract, InternetService, PaymentMethod,
    SeniorCitizen, tenure, MonthlyCharges, PaperlessBilling, gender, TechSupport,
    OnlineSecurity, Partner, Dependents, MultipleLines

17. run_restricted_pandas
    args: code (string) — a pandas expression using df, e.g.
    df.groupby('Contract')['MonthlyCharges'].mean()

18. get_dataset_metadata
    args: {} — row counts, churn rate, schema. Use only when the question
    actually needs baseline dataset facts.
"""

FREE_MODELS_POOL = [
    "openrouter/free",
    "openai/gpt-oss-20b:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "z-ai/glm-5.2:free",
]


def is_llm_available() -> bool:
    load_dotenv()
    return bool(os.getenv("OPENROUTER_API_KEY", "").strip() or os.getenv("GROQ_API_KEY", "").strip())


def _parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fenced:
        text = fenced.group(1).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def call_llm(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 1200,
) -> Optional[str]:
    """Chat completion via OpenRouter, then Groq."""
    load_dotenv()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if not openrouter_key and not groq_key:
        return None

    if openrouter_key:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {openrouter_key}",
            "HTTP-Referer": "http://localhost:5173",
            "X-Title": "Adept Autonomous Data Analyst",
            "Content-Type": "application/json",
        }
        preferred_model = os.getenv("DEFAULT_MODEL", "openrouter/free").strip()
        models_to_try = [preferred_model] + [m for m in FREE_MODELS_POOL if m != preferred_model]

        with httpx.Client(timeout=25.0) as client:
            for model_candidate in models_to_try:
                try:
                    payload = {
                        "model": model_candidate,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    res = client.post(url, headers=headers, json=payload)
                    if res.status_code == 200:
                        choices = res.json().get("choices", [])
                        if choices:
                            content = (choices[0].get("message") or {}).get("content") or ""
                            if content.strip():
                                return content.strip()
                except Exception:
                    continue

    if groq_key:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {groq_key}",
            "Content-Type": "application/json",
        }
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            with httpx.Client(timeout=20.0) as client:
                res = client.post(url, headers=headers, json=payload)
                if res.status_code == 200:
                    choices = res.json().get("choices", [])
                    if choices:
                        content = (choices[0].get("message") or {}).get("content") or ""
                        if content.strip():
                            return content.strip()
        except Exception as exc:
            print(f"[LLM Client] Groq request failed: {exc}")

    return None


def plan_with_llm(question: str, repair_context: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Ask the model whether tools are needed and, if so, which ones."""
    if not is_llm_available():
        return None

    system_prompt = (
        "You are the planner for a telecom customer-churn analyst.\n"
        "You do not answer from world knowledge. You either (a) call dataset/model "
        "tools, or (b) reply directly without tools.\n\n"
        "DECISION RULES:\n"
        "- If the question is unrelated to this churn dataset (sports, news, trivia, "
        "recipes, weather, celebrities, politics, homework, general chat that is not "
        "about these customers): set needs_tools=false, tool_calls=[], and write a "
        "short direct_answer that you only analyse this telecom churn dataset. "
        "Do not pretend to look anything up.\n"
        "- If it is a greeting or 'what can you do': needs_tools=false, tool_calls=[], "
        "direct_answer introducing yourself and listing example churn questions. "
        "Do not call get_dataset_metadata just to say hello.\n"
        "- If it is about these customers, churn, contracts, tenure, revenue, "
        "predictions, or what-if scenarios: needs_tools=true, pick only the tools "
        "required, fill arguments yourself (customer IDs, column names, overrides).\n"
        "- Never call tools because the user asked something you cannot answer.\n\n"
        f"{TOOLS_SPEC}\n\n"
        "Respond with JSON only:\n"
        "{\n"
        '  "needs_tools": true or false,\n'
        '  "reasoning": "one sentence",\n'
        '  "plan_steps": ["1. ...", "2. ..."],\n'
        '  "tool_calls": [{"tool": "name", "args": {}}],\n'
        '  "direct_answer": "string or null"\n'
        "}"
    )

    user_content = f"User question: {question}"
    if repair_context:
        user_content += (
            "\n\nPrevious tool run failed. Repair the plan using this feedback. "
            "Choose different tools or arguments, or answer without tools if the "
            f"question cannot be served:\n{repair_context}"
        )

    raw = call_llm(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.0,
        max_tokens=800,
    )
    parsed = _parse_json_object(raw or "")
    if not parsed:
        return None

    tool_calls = parsed.get("tool_calls") or []
    if isinstance(tool_calls, dict):
        tool_calls = [tool_calls]
    normalized: List[Dict[str, Any]] = []
    for item in tool_calls:
        if not isinstance(item, dict):
            continue
        if "tool" not in item and "name" in item:
            item = {"tool": item["name"], "args": item.get("args") or item.get("arguments") or {}}
        if "tool" in item:
            normalized.append({"tool": item["tool"], "args": item.get("args") or {}})

    if "tool" in parsed and not normalized:
        normalized = [{"tool": parsed["tool"], "args": parsed.get("args") or {}}]

    needs_tools = bool(parsed.get("needs_tools", bool(normalized)))
    if parsed.get("needs_tools") is False:
        needs_tools = False
        normalized = []

    plan_steps = parsed.get("plan_steps") or []
    if not isinstance(plan_steps, list):
        plan_steps = [str(plan_steps)]
    if not plan_steps:
        plan_steps = [
            parsed.get("reasoning") or "1. Interpret the question",
            "2. Call tools only if they are required",
        ]

    return {
        "needs_tools": needs_tools,
        "reasoning": parsed.get("reasoning") or "",
        "plan_steps": plan_steps,
        "tool_calls": normalized if needs_tools else [],
        "direct_answer": parsed.get("direct_answer") or None,
    }


def synthesize_with_llm(
    question: str,
    execution_trace: List[Dict[str, Any]],
    plan_steps: List[str],
    direct_answer: Optional[str] = None,
) -> Optional[str]:
    """Write the user-facing answer. Grounded on the tool trace when tools ran."""
    if not is_llm_available():
        return None

    if not execution_trace:
        if direct_answer:
            return str(direct_answer)
        raw = call_llm(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a telecom churn analyst. No dataset tools were used. "
                        "If the question is outside this churn dataset, say so plainly "
                        "and do not invent sports, news, or trivia answers. Offer churn "
                        "questions the user could ask instead. Markdown is fine. "
                        "Do not fabricate statistics."
                    ),
                },
                {"role": "user", "content": f"User question: {question}"},
            ],
            temperature=0.2,
            max_tokens=500,
        )
        return raw

    trace_context = json.dumps(execution_trace, indent=2, default=str)
    system_prompt = (
        "You are the Adept churn analyst. Answer using only the execution trace.\n"
        "Every number, percentage, count, and dollar figure must appear in the trace.\n"
        "Write like a senior analyst: direct, structured Markdown, tables when useful.\n"
        "If a tool failed, explain that failure instead of guessing."
    )
    user_prompt = (
        f"User question: {question}\n\n"
        f"Plan: {json.dumps(plan_steps)}\n\n"
        f"Execution trace:\n```json\n{trace_context}\n```"
    )
    return call_llm(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1400,
    )
