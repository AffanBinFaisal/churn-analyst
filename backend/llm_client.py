"""LLM Client Integration for OpenRouter & Groq API.

Provides dynamic LLM multi-step planning, tool parameter generation, and natural-language
response synthesis with strict ground-truth verification against execution traces.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv
import httpx

load_dotenv()

AVAILABLE_TOOLS_SPEC = """
AVAILABLE TOOLS:
1. predict_churn_risk:
   - customer_id (string, optional): e.g. "7590-VHVEG"
   - overrides (dict, optional): hypothetical what-if parameter changes, e.g. {"Contract": "Two year", "TechSupport": "Yes"}
2. get_top_risk_customers:
   - limit (integer, default: 10)
3. get_best_customers:
   - limit (integer, default: 5)
   - sort_by (string, default: "highest_spend", options: "highest_spend", "lowest_risk", "longest_tenure")
4. get_global_feature_importance:
   - top_k (integer, default: 10): returns top positive and negative churn drivers & odds-ratios.
5. get_revenue_risk_trend:
   - computes total MRR, ARR, churned MRR at risk, and contract revenue breakdown.
6. get_customer_cohort_analysis:
   - computes tenure cohort retention curves (0-12m, 13-24m, 25-48m, 49-72m) and churn decay.
7. get_payment_method_risk_analysis:
   - analyzes payment method churn rates, friction, and automatic vs electronic check exposure.
8. get_senior_citizen_demographic_deepdive:
   - demographic analysis comparing senior citizens vs non-seniors on spend, fiber, tech support, and churn.
9. get_service_bundling_matrix:
   - analyzes cross-product addon attach rates and how bundling drops churn risk from 42% down to 10%.
10. get_clv_distribution_analysis:
    - computes Customer Lifetime Value (CLV) stratification (Tier 1/2/3) and high-value churn risk.
11. get_outlier_anomaly_detection:
    - flags statistical anomalies (e.g. high spend 0-1m tenure, veteran customers on month-to-month contracts).
12. get_competitive_risk_summary:
    - executive briefing of top vulnerabilities, protective retention anchors, and revenue risk.
13. get_segment_comparison:
    - col_a (string): primary category e.g. "InternetService", "Contract", "SeniorCitizen", "PaymentMethod"
    - col_b (string, optional): secondary category for sub-segmentation
14. get_feature_correlation_matrix:
    - computes linear correlations of numerical/binary features against churn.
15. get_bivariate_cross_tab:
    - row_col (string): row feature e.g. "Contract"
    - col_col (string): column feature e.g. "InternetService"
16. get_column_distribution:
    - column (string): e.g. "Contract", "InternetService", "PaymentMethod", "SeniorCitizen", "tenure", "MonthlyCharges", "PaperlessBilling", "gender"
17. run_restricted_pandas:
    - code (string): safe pandas python expression to run against 'df', e.g. "df.groupby('Contract')['MonthlyCharges'].mean()"
18. get_dataset_metadata / system_greeting:
    - returns total records, overall churn rate, column schema, and summary statistics / greetings.
"""

FREE_MODELS_POOL = [
    "openrouter/free",
    "openai/gpt-oss-20b:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "z-ai/glm-5.2:free",
]


def is_llm_available() -> bool:
    """Check if an active API key is configured."""
    load_dotenv()
    return bool(os.getenv("OPENROUTER_API_KEY", "").strip() or os.getenv("GROQ_API_KEY", "").strip())


def call_llm(
    messages: List[Dict[str, str]],
    temperature: float = 0.3,
    max_tokens: int = 1200,
) -> Optional[str]:
    """Dispatch chat completion call to OpenRouter or Groq with automatic model cascade."""
    load_dotenv()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if not openrouter_key and not groq_key:
        return None

    # Priority 1: OpenRouter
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
                        data = res.json()
                        choices = data.get("choices", [])
                        if choices:
                            return choices[0]["message"]["content"].strip()
                except Exception:
                    continue

    # Priority 2: Groq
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
                    data = res.json()
                    choices = data.get("choices", [])
                    if choices:
                        return choices[0]["message"]["content"].strip()
        except Exception as exc:
            print(f"[LLM Client Warning] Groq request failed: {exc}.")

    return None


def plan_with_llm(question: str) -> Optional[Dict[str, Any]]:
    """Use LLM to interpret user query and generate structured multi-tool plan and calls."""
    if not is_llm_available():
        return None

    system_prompt = (
        "You are the Planner Node for an Autonomous Data Analyst Agent.\n"
        "Analyze the user's question and select ONE OR MORE tools and parameters needed to comprehensively answer the question.\n"
        "IMPORTANT: If the user asks a multi-part question (e.g. asking for customer risk AND revenue trend AND cohort curves), return ALL corresponding tools in the 'tool_calls' array so they are executed together in one go.\n\n"
        f"{AVAILABLE_TOOLS_SPEC}\n\n"
        "OUTPUT FORMAT (STRICT JSON ONLY, no other text):\n"
        "```json\n"
        "{\n"
        '  "plan_steps": ["1. ...", "2. ..."],\n'
        '  "tool_calls": [\n'
        '    {"tool": "predict_churn_risk", "args": {"customer_id": "7590-VHVEG"}},\n'
        '    {"tool": "get_revenue_risk_trend", "args": {}}\n'
        '  ]\n'
        "}\n"
        "```"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"User Question: {question}"},
    ]

    raw_response = call_llm(messages, temperature=0.0, max_tokens=700)
    if not raw_response:
        return None

    try:
        match = re.search(r"\{[\s\S]*\}", raw_response)
        if match:
            clean_json = match.group(0).strip()
            parsed = json.loads(clean_json)
            # Normalize single-tool format to tool_calls list
            if "tool" in parsed and "tool_calls" not in parsed:
                parsed["tool_calls"] = [{"tool": parsed["tool"], "args": parsed.get("args", {})}]
            if "plan_steps" in parsed and "tool_calls" in parsed and len(parsed["tool_calls"]) > 0:
                return parsed
    except Exception as exc:
        print(f"[LLM Planner Parse Warning]: {exc}")

    return None


def synthesize_with_llm(
    question: str, execution_trace: List[Dict[str, Any]], plan_steps: List[str]
) -> Optional[str]:
    """Synthesize dynamic natural-language response using LLM grounded strictly on computed data trace."""
    if not is_llm_available() or not execution_trace:
        return None

    trace_context = json.dumps(execution_trace, indent=2, default=str)

    system_prompt = (
        "You are the Adept Autonomous Data Analyst Agent. "
        "Your job is to answer the user's business query directly, dynamically, and insightfully using the verified computed execution trace provided below.\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. Directly and specifically answer the user's question with full analytical depth.\n"
        "2. Write like a senior data scientist / strategist — clear, thoughtful, and analytical. Never repeat robotic boilerplate.\n"
        "3. STRICT GROUNDING: Every specific number, percentage, count, tenure, or dollar figure in your response MUST match the trace.\n"
        "4. Structure your response with clean Markdown headers (###), bullet points, and tables where helpful.\n"
        "5. Provide actionable business context for why these patterns exist and what the retention recommendation should be."
    )

    user_prompt = (
        f"User Question: {question}\n\n"
        f"Agent Plan Steps: {json.dumps(plan_steps)}\n\n"
        f"Verified Execution Trace & Computed Data:\n```json\n{trace_context}\n```\n\n"
        "Please provide the tailored analytical response addressing the user's question:"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    return call_llm(messages, temperature=0.3, max_tokens=1400)
