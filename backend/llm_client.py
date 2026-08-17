"""LLM Client Integration for OpenRouter & Groq API.

Provides dynamic LLM multi-step planning, tool parameter generation, and grounded
response synthesis with graceful fallback to deterministic analysis.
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
3. get_revenue_risk_trend:
   - computes total MRR, churned MRR at risk, and contract revenue breakdown.
4. get_column_distribution:
   - column (string): e.g. "Contract", "InternetService", "PaymentMethod", "SeniorCitizen", "tenure", "MonthlyCharges", "PaperlessBilling", "gender"
5. run_restricted_pandas:
   - code (string): safe pandas python expression to run against 'df', e.g. "df.groupby('Contract')['Churn'].mean()"
6. get_dataset_metadata:
   - returns total records, overall churn rate, column schema, and summary statistics.
7. system_greeting:
   - for greetings ("hi", "hello", "who are you")
"""


def is_llm_available() -> bool:
    """Check if an active API key is configured."""
    load_dotenv()
    return bool(os.getenv("OPENROUTER_API_KEY", "").strip() or os.getenv("GROQ_API_KEY", "").strip())


def call_llm(
    messages: List[Dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int = 1000,
) -> Optional[str]:
    """Dispatch chat completion call to OpenRouter or Groq."""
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
        model = os.getenv("DEFAULT_MODEL", "meta-llama/llama-3.3-70b-instruct:free").strip()
        if model == "llama-3.3-70b-versatile":
            model = "meta-llama/llama-3.3-70b-instruct:free"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            with httpx.Client(timeout=25.0) as client:
                res = client.post(url, headers=headers, json=payload)
                if res.status_code == 200:
                    data = res.json()
                    return data["choices"][0]["message"]["content"].strip()
                else:
                    # Fallback to secondary model if primary free tier has capacity issue
                    fallback_payload = {
                        "model": "google/gemma-2-9b-it:free",
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    res2 = client.post(url, headers=headers, json=fallback_payload)
                    if res2.status_code == 200:
                        return res2.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            print(f"[LLM Client Warning] OpenRouter request failed: {exc}.")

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
                    return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            print(f"[LLM Client Warning] Groq request failed: {exc}.")

    return None


def plan_with_llm(question: str) -> Optional[Dict[str, Any]]:
    """Use LLM to interpret user query and generate structured plan and tool calls."""
    if not is_llm_available():
        return None

    system_prompt = (
        "You are the Planner Node for an Autonomous Data Analyst Agent.\n"
        "Analyze the user's question and select the exact tool and parameters to run.\n\n"
        f"{AVAILABLE_TOOLS_SPEC}\n\n"
        "OUTPUT FORMAT (STRICT JSON ONLY):\n"
        "```json\n"
        "{\n"
        '  "plan_steps": ["1. ...", "2. ..."],\n'
        '  "tool": "predict_churn_risk|get_top_risk_customers|get_revenue_risk_trend|get_column_distribution|run_restricted_pandas|get_dataset_metadata|system_greeting",\n'
        '  "args": { ... }\n'
        "}\n"
        "```"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"User Question: {question}"},
    ]

    raw_response = call_llm(messages, temperature=0.0, max_tokens=500)
    if not raw_response:
        return None

    try:
        # Extract JSON from code fences or raw string
        clean_json = raw_response
        if "```json" in clean_json:
            clean_json = clean_json.split("```json")[1].split("```")[0].strip()
        elif "```" in clean_json:
            clean_json = clean_json.split("```")[1].split("```")[0].strip()

        parsed = json.loads(clean_json)
        if "plan_steps" in parsed and "tool" in parsed:
            return parsed
    except Exception as exc:
        print(f"[LLM Planner Parse Warning]: {exc}")

    return None


def synthesize_with_llm(
    question: str, execution_trace: List[Dict[str, Any]], plan_steps: List[str]
) -> Optional[str]:
    """Synthesize response using LLM grounded strictly on computed data trace."""
    if not is_llm_available() or not execution_trace:
        return None

    trace_context = json.dumps(execution_trace, indent=2, default=str)

    system_prompt = (
        "You are the Adept Autonomous Data Analyst Agent. "
        "Your job is to answer the user's business query using ONLY the verified computed execution trace provided below.\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. DO NOT invent, hallucinate, or extrapolate any numbers, percentages, or metrics not present in the trace.\n"
        "2. State all findings clearly using Markdown headers (###), bullet points, and tables where helpful.\n"
        "3. If a What-If simulation was run, highlight the baseline risk, projected risk, and net delta impact.\n"
        "4. If a single customer was scored, list their top risk drivers and protective factors with exact weights from the trace.\n"
        "5. Be concise, professional, and actionable."
    )

    user_prompt = (
        f"User Question: {question}\n\n"
        f"Agent Plan Steps: {json.dumps(plan_steps)}\n\n"
        f"Verified Execution Trace & Computed Data:\n```json\n{trace_context}\n```\n\n"
        "Please provide the final grounded analytical response:"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    return call_llm(messages, temperature=0.1, max_tokens=1000)
