"""Text embeddings for semantic chat-cache matching.

Primary path: OpenRouter `/embeddings` (same API key as the planner).
Vectors are L2-normalized so nearest-neighbor search is a dot product.
"""
from __future__ import annotations

import os
from typing import List, Optional

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODELS = [
    "qwen/qwen3-embedding-8b",
    "qwen/qwen3-embedding-0.6b",
    "openai/text-embedding-3-small",
    "google/gemini-embedding-001",
]

_WORKING_MODEL: Optional[str] = None
_UNAVAILABLE = False


def embeddings_configured() -> bool:
    load_dotenv()
    if os.getenv("CACHE_SEMANTIC_ENABLED", "true").strip().lower() in {"0", "false", "no"}:
        return False
    return bool(os.getenv("OPENROUTER_API_KEY", "").strip())


def embedding_status() -> dict:
    return {
        "configured": embeddings_configured(),
        "available": embeddings_configured() and not _UNAVAILABLE,
        "model": _WORKING_MODEL or os.getenv("EMBEDDING_MODEL", "").strip() or None,
    }


def _models_to_try() -> List[str]:
    preferred = os.getenv("EMBEDDING_MODEL", "").strip()
    models = [preferred] if preferred else []
    models.extend(m for m in EMBEDDING_MODELS if m not in models)
    if _WORKING_MODEL and _WORKING_MODEL in models:
        models.remove(_WORKING_MODEL)
        models.insert(0, _WORKING_MODEL)
    return models


def embed_text(text: str) -> Optional[np.ndarray]:
    """Return a unit-normalized embedding, or None if embeddings are unavailable."""
    global _WORKING_MODEL, _UNAVAILABLE
    load_dotenv()
    if _UNAVAILABLE or not embeddings_configured():
        return None

    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    payload_input = (text or "").strip()
    if not payload_input:
        return None

    headers = {
        "Authorization": f"Bearer {key}",
        "HTTP-Referer": "http://localhost:5173",
        "X-Title": "Adept Autonomous Data Analyst",
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=20.0) as client:
        for model in _models_to_try():
            try:
                res = client.post(
                    "https://openrouter.ai/api/v1/embeddings",
                    headers=headers,
                    json={"model": model, "input": payload_input},
                )
                if res.status_code != 200:
                    continue
                data = res.json().get("data") or []
                if not data:
                    continue
                vec = np.asarray(data[0].get("embedding"), dtype=np.float32)
                if vec.size == 0:
                    continue
                norm = float(np.linalg.norm(vec))
                if norm == 0:
                    continue
                _WORKING_MODEL = model
                return vec / norm
            except Exception:
                continue

    _UNAVAILABLE = True
    return None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))
