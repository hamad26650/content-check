"""Typed HTTP request and response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class EmailRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class URLRequest(BaseModel):
    url: str = Field(min_length=1, max_length=8_000)


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    analysis: dict[str, Any]
    risk_assessment: dict[str, Any]


class PDFRequest(BaseModel):
    result: dict[str, Any]


class HistoryRequest(BaseModel):
    save: Literal[True]
    result: dict[str, Any]


class ErrorBody(BaseModel):
    error: dict[str, str]
