"""Request identifiers, structured API errors, and per-client rate limiting."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque
from threading import Lock
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Attach a request id without logging request content."""

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        candidate = request.headers.get("x-request-id", "")
        try:
            request_id = str(uuid.UUID(candidate)) if candidate else str(uuid.uuid4())
        except ValueError:
            request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple process-local sliding window; use a shared gateway in multi-worker deployments."""

    def __init__(self, app: Any, limit: int = 120, window_seconds: int = 60) -> None:
        super().__init__(app)
        self.limit = limit
        self.window_seconds = window_seconds
        self.requests: dict[str, deque[float]] = defaultdict(deque)
        self.lock = Lock()

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        client = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with self.lock:
            bucket = self.requests[client]
            while bucket and now - bucket[0] >= self.window_seconds:
                bucket.popleft()
            if len(bucket) >= self.limit:
                request_id = getattr(request.state, "request_id", "unknown")
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": {
                            "code": "RATE_LIMITED",
                            "message": "Request rate limit exceeded; try again shortly.",
                            "request_id": request_id,
                        }
                    },
                )
            bucket.append(now)
        return await call_next(request)


async def http_error(request: Request, exc: Exception) -> JSONResponse:
    """Wrap API errors in a stable shape while keeping internal details private."""
    from fastapi import HTTPException

    if isinstance(exc, HTTPException):
        status = exc.status_code
        detail = exc.detail
        if isinstance(detail, dict) and "code" in detail:
            code, message = (
                str(detail["code"]),
                str(detail.get("message", "Request could not be completed.")),
            )
        else:
            code, message = "HTTP_ERROR", str(detail)
    else:
        status, code, message = (
            500,
            "INTERNAL_ERROR",
            "The request could not be completed.",
        )
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": getattr(request.state, "request_id", "unknown"),
            }
        },
    )
