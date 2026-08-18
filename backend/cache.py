"""In-process TTL LRU cache.

Used for deterministic analytics, predictions, and identical chat queries.
The dataset is static at runtime, so cached answers stay valid until TTL expiry
or process restart. Swap this store for Redis if you run multiple workers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Tuple


def _ttl_seconds(env_name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(env_name, str(default))))
    except ValueError:
        return default


def _max_items() -> int:
    try:
        return max(16, int(os.getenv("CACHE_MAX_ITEMS", "256")))
    except ValueError:
        return 256


def make_key(*parts: Any) -> str:
    payload = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TTLCache:
    def __init__(self, max_items: int = 256) -> None:
        self.max_items = max_items
        self._data: OrderedDict[str, Tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Tuple[bool, Any]:
        now = time.monotonic()
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.misses += 1
                return False, None
            expires_at, value = item
            if expires_at <= now:
                self._data.pop(key, None)
                self.misses += 1
                return False, None
            self._data.move_to_end(key)
            self.hits += 1
            return True, copy.deepcopy(value)

    def set(self, key: str, value: Any, ttl: int) -> None:
        if ttl <= 0:
            return
        expires_at = time.monotonic() + ttl
        stored = copy.deepcopy(value)
        with self._lock:
            self._data[key] = (expires_at, stored)
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            live = sum(1 for exp, _ in self._data.values() if exp > now)
            total = self.hits + self.misses
            hit_rate = round(self.hits / total, 3) if total else 0.0
            payload = {
                "enabled": os.getenv("CACHE_ENABLED", "true").strip().lower() not in {"0", "false", "no"},
                "items": live,
                "max_items": self.max_items,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": hit_rate,
                "ttl_seconds": {
                    "analytics": _ttl_seconds("CACHE_TTL_ANALYTICS", 600),
                    "predict": _ttl_seconds("CACHE_TTL_PREDICT", 600),
                    "chat": _ttl_seconds("CACHE_TTL_CHAT", 300),
                },
            }
        payload["semantic"] = SEMANTIC_CHAT.stats()
        try:
            from backend.embeddings import embedding_status
            payload["embeddings"] = embedding_status()
        except Exception:
            payload["embeddings"] = {"configured": False, "available": False, "model": None}
        return payload


CACHE = TTLCache(max_items=_max_items())


def cache_enabled() -> bool:
    return os.getenv("CACHE_ENABLED", "true").strip().lower() not in {"0", "false", "no"}


def cached(namespace: str, ttl_env: str, ttl_default: int) -> Callable:
    """Memoize a pure function. Arguments must be JSON-serializable."""

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not cache_enabled():
                return fn(*args, **kwargs)
            key = make_key(namespace, fn.__name__, args, kwargs)
            hit, value = CACHE.get(key)
            if hit:
                return value
            result = fn(*args, **kwargs)
            CACHE.set(key, result, _ttl_seconds(ttl_env, ttl_default))
            return result

        return wrapper

    return decorator


analytics_cached = cached("analytics", "CACHE_TTL_ANALYTICS", 600)
predict_cached = cached("predict", "CACHE_TTL_PREDICT", 600)
chat_cached = cached("chat", "CACHE_TTL_CHAT", 300)


def _semantic_threshold() -> float:
    try:
        return min(0.99, max(0.5, float(os.getenv("CACHE_SEMANTIC_THRESHOLD", "0.88"))))
    except ValueError:
        return 0.88


def _semantic_enabled() -> bool:
    if not cache_enabled():
        return False
    return os.getenv("CACHE_SEMANTIC_ENABLED", "true").strip().lower() not in {"0", "false", "no"}


def semantic_cache_enabled() -> bool:
    return _semantic_enabled()


def semantic_threshold() -> float:
    return _semantic_threshold()


class SemanticChatIndex:
    """Nearest-neighbor index over cached chat questions (cosine similarity)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: List[Dict[str, Any]] = []
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def add(self, question: str, embedding: Any, value: Any, ttl: int) -> None:
        if ttl <= 0 or embedding is None:
            return
        with self._lock:
            self._entries.append(
                {
                    "question": question,
                    "embedding": embedding,
                    "value": copy.deepcopy(value),
                    "expires_at": time.monotonic() + ttl,
                }
            )
            max_items = _max_items()
            if len(self._entries) > max_items:
                self._entries = self._entries[-max_items:]

    def lookup(self, question: str, embedding: Any, threshold: float) -> Tuple[bool, Any, Dict[str, Any]]:
        from backend.embeddings import cosine

        now = time.monotonic()
        with self._lock:
            self._entries = [e for e in self._entries if e["expires_at"] > now]
            best = None
            best_score = -1.0
            for entry in self._entries:
                if not _questions_compatible(question, entry["question"]):
                    continue
                score = cosine(embedding, entry["embedding"])
                if score > best_score:
                    best_score = score
                    best = entry
            if best is None or best_score < threshold:
                self.misses += 1
                return False, None, {"similarity": round(max(best_score, 0.0), 4)}
            self.hits += 1
            payload = copy.deepcopy(best["value"])
            meta = {
                "similarity": round(best_score, 4),
                "matched_question": best["question"],
            }
            return True, payload, meta

    def stats(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            live = sum(1 for e in self._entries if e["expires_at"] > now)
            total = self.hits + self.misses
            return {
                "enabled": _semantic_enabled(),
                "items": live,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else 0.0,
                "threshold": _semantic_threshold(),
            }


def _questions_compatible(a: str, b: str) -> bool:
    """Reject near-neighbors that clearly ask for a different entity or number."""
    import re

    id_re = re.compile(r"\b[0-9]{4}-[A-Z0-9]{5,6}\b", re.IGNORECASE)
    ids_a = {m.group(0).upper() for m in id_re.finditer(a)}
    ids_b = {m.group(0).upper() for m in id_re.finditer(b)}
    if ids_a != ids_b:
        return False

    stripped_a = id_re.sub(" ", a)
    stripped_b = id_re.sub(" ", b)
    nums_a = set(re.findall(r"\d+(?:\.\d+)?", stripped_a))
    nums_b = set(re.findall(r"\d+(?:\.\d+)?", stripped_b))
    if nums_a and nums_b and nums_a != nums_b:
        return False

    wa, wb = max(len(a.split()), 1), max(len(b.split()), 1)
    ratio = min(wa, wb) / max(wa, wb)
    return ratio >= 0.4


SEMANTIC_CHAT = SemanticChatIndex()


def clear_all_caches() -> None:
    CACHE.clear()
    SEMANTIC_CHAT.clear()
