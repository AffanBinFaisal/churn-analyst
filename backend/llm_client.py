"""LLM Client Integration for OpenRouter & Groq API.

Provides dynamic multi-step planning and grounded response synthesis with
graceful fallback to deterministic analysis if no API key is provided or rate limits occur.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import httpx

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "meta-llama/llama-3.3-70b-instruct:free").strip()


def is_llm_available() -> bool:
    """Check if an active API key is configured."""
    return bool(OPENROUTER_API_KEY or GROQ_API_KEY)


def call_llm(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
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
        # Use user-specified model or standard high quality default
        model = os.getenv("DEFAULT_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
        # If model starts with llama and not provider prefixed for openrouter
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
            print(f"[LLM Client Warning] OpenRouter request failed: {exc}. Using deterministic fallback.")

    # Priority 2: Groq
    if groq_key:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {groq_key}",
            "Content-Type": "application/json",
        }
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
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
            print(f"[LLM Client Warning] Groq request failed: {exc}. Using deterministic fallback.")

    return None


def synthesize_with_llm(
    question: str, execution_trace: List[Dict[str, Any]], plan_steps: List[str]
) -> Optional[str]:
    """Synthesize response using LLM grounded strictly on computed data trace."""
    if not is_llm_available() or not execution_trace:
        return None

    # Convert trace to clean JSON context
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
