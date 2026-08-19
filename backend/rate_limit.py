"""In-memory per-IP rate limiting for FastAPI.

Uses a sliding window counter. Suitable for single-process deployments;
for multi-worker production, swap to Redis-backed storage.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from typing import Callable, Deque, Dict, Tuple

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


def _parse_limit(spec: str) -> Tuple[int, int]:
    """Parse '30/minute' or '100/hour' into (max_requests, window_seconds)."""
    parts = spec.strip().lower().split("/")
    if len(parts) != 2:
        return 60, 60
    try:
        count = int(parts[0])
    except ValueError:
        count = 60
    unit = parts[1].rstrip("s")
    windows = {"second": 1, "minute": 60, "hour": 3600, "day": 86400}
    return count, windows.get(unit, 60)


class RateLimitStore:
    """Thread-unsafe sliding window store (fine for asyncio single event loop)."""

    def __init__(self) -> None:
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window_sec: int) -> Tuple[bool, int, int]:
        now = time.monotonic()
        cutoff = now - window_sec
        bucket = self._hits[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(window_sec - (now - bucket[0])))
            return False, 0, retry_after
        bucket.append(now)
        remaining = max(0, limit - len(bucket))
        return True, remaining, 0

    def reset(self) -> None:
        self._hits.clear()


_STORE = RateLimitStore()


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return "unknown"


def _route_limit(path: str) -> Tuple[int, int]:
    chat_limit = os.getenv("RATE_LIMIT_CHAT", "12/minute")
    predict_limit = os.getenv("RATE_LIMIT_PREDICT", "30/minute")
    default_limit = os.getenv("RATE_LIMIT_DEFAULT", "120/minute")

    if path in ("/api/chat", "/api/chat/stream"):
        return _parse_limit(chat_limit)
    if path.startswith("/api/predict") or path == "/api/data/sandbox-query":
        return _parse_limit(predict_limit)
    if path.startswith("/api/"):
        return _parse_limit(default_limit)
    return _parse_limit("300/minute")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Return 429 when a client exceeds configured request quotas."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.method == "OPTIONS":
            return await call_next(request)

        limit, window = _route_limit(request.url.path)
        if limit <= 0:
            return await call_next(request)

        key = f"{_client_key(request)}:{request.url.path}"
        allowed, remaining, retry_after = _STORE.check(key, limit, window)

        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Please wait before retrying.",
                    "retry_after_seconds": retry_after,
                },
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
