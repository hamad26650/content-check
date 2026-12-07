"""FastAPI application factory and lifecycle management."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.api.v1 import router
from backend.app.core.http import RateLimitMiddleware, RequestIdMiddleware, http_error
from backend.app.services.model_registry import ModelRegistry

logger = logging.getLogger("authenticity.api")
MAX_REQUEST_BYTES = 18 * 1024 * 1024


class BodyLimitMiddleware(BaseHTTPMiddleware):
    """Reject declared oversized bodies before multipart parsing or model inference."""

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        length = request.headers.get("content-length")
        if length:
            try:
                too_large = int(length) > MAX_REQUEST_BYTES
            except ValueError:
                too_large = True
            if too_large:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "code": "REQUEST_TOO_LARGE",
                            "message": "Request exceeds the 18 MiB limit.",
                            "request_id": getattr(
                                request.state, "request_id", "unknown"
                            ),
                        }
                    },
                )
        return await call_next(request)


def create_app(registry: Any | None = None, rate_limit: int = 120) -> FastAPI:
    """Create a testable app; production startup warms each configured model once."""
    model_registry = registry or ModelRegistry()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry.load_all()
        yield

    app = FastAPI(
        title="Digital Content Authenticity & Scam Detection Platform API",
        description="Probabilistic, explainable local screening for messages, URLs, images, and screenshots.",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.registry = model_registry
    app.add_middleware(RateLimitMiddleware, limit=rate_limit, window_seconds=60)
    app.add_middleware(BodyLimitMiddleware)
    origins = [
        value.strip()
        for value in os.getenv(
            "AUTHENTICITY_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if value.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )
    app.add_middleware(RequestIdMiddleware)
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del exc
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request fields are invalid or exceed their allowed size.",
                    "request_id": getattr(request.state, "request_id", "unknown"),
                }
            },
        )

    @app.exception_handler(Exception)
    async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled request failure (%s)", type(exc).__name__)
        return await http_error(request, exc)

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: Exception) -> JSONResponse:
        return await http_error(request, exc)

    return app


app = create_app()
