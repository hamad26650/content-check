"""Versioned content analysis and explicit history endpoints."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from backend.app.core.risk_engine import RiskEngine
from backend.app.schemas.api import (
    AnalysisResponse,
    EmailRequest,
    HistoryRequest,
    PDFRequest,
    TextRequest,
    URLRequest,
)
from backend.app.services.file_validation import read_image_upload
from backend.app.services.history import delete_result, save_result
from backend.app.services.model_registry import ModelUnavailable
from backend.app.services.pdf_report import render_pdf
from ml.forensics.predictor import analyze as analyze_forensics
from ml.screenshot_pipeline import ScreenshotPipeline

logger = logging.getLogger("authenticity.api")
router = APIRouter(prefix="/api/v1")
risk_engine = RiskEngine()
ROOT = Path(__file__).resolve().parents[3]


def _model(request: Request, name: str) -> Any:
    try:
        return request.app.state.registry.get(name)
    except ModelUnavailable as exc:
        raise HTTPException(
            status_code=503, detail={"code": "MODEL_UNAVAILABLE", "message": str(exc)}
        ) from exc


def _pipeline(request: Request) -> ScreenshotPipeline:
    return ScreenshotPipeline(
        nlp=_model(request, "scam"),
        url=_model(request, "url"),
        image=_model(request, "ai_image"),
    )


def _risk_components(
    analysis: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[str]]:
    modules: dict[str, dict[str, Any]] = {}
    signals: list[dict[str, Any]] = []
    notes: list[str] = []
    nested = analysis.get("screenshot")
    sources = [analysis] + ([nested] if isinstance(nested, dict) else [])
    scam_blocks = []
    for source in sources:
        candidate = source.get("text")
        if not isinstance(candidate, dict):
            candidate = source.get("message_assessment")
        scam_blocks.append(candidate)
    for scam in scam_blocks:
        if isinstance(scam, dict) and "scam_probability" in scam:
            if "scam" not in modules or float(scam["scam_probability"]) > float(
                modules["scam"]["scam_probability"]
            ):
                modules["scam"] = scam
            signals.extend(
                signal for signal in scam.get("signals", []) if isinstance(signal, dict)
            )
    url_result = analysis.get("url")
    if isinstance(url_result, dict) and "phishing_probability" in url_result:
        modules["url"] = url_result
    urls = [
        row
        for source in sources
        for row in source.get("urls", [])
        if isinstance(source.get("urls", []), list)
    ]
    for row in urls:
        item = row.get("assessment") if isinstance(row, dict) else None
        if isinstance(item, dict) and "phishing_probability" in item:
            if "url" not in modules or float(item["phishing_probability"]) > float(
                modules["url"]["phishing_probability"]
            ):
                modules["url"] = item
    image_result = analysis.get("image")
    if isinstance(image_result, dict) and "ai_probability" in image_result:
        modules["ai_image"] = image_result
    image_rows = [
        item
        for source in sources
        for item in source.get("image_assessments", [])
        if isinstance(source.get("image_assessments", []), list)
    ]
    for item in image_rows:
        if isinstance(item, dict) and "ai_probability" in item:
            if "ai_image" not in modules or float(item["ai_probability"]) > float(
                modules["ai_image"]["ai_probability"]
            ):
                modules["ai_image"] = item
    for source in sources:
        forensic = source.get("forensics")
        if isinstance(forensic, dict) and "manipulation_score" in forensic:
            modules["manipulation"] = forensic
            notes.extend(str(value) for value in forensic.get("caveats", []))
        for block in source.values():
            if isinstance(block, dict):
                notes.extend(
                    str(value)
                    for value in block.get("warnings", [])
                    if isinstance(value, str)
                )
    notes.extend(
        str(value) for value in analysis.get("warnings", []) if isinstance(value, str)
    )
    return modules, signals, notes


def _response(analysis: dict[str, Any]) -> dict[str, Any]:
    modules, signals, notes = _risk_components(analysis)
    return {
        "analysis": analysis,
        "risk_assessment": risk_engine.assess(modules, signals, notes),
    }


def _metrics_summary(filename: str, section: str) -> dict[str, Any]:
    try:
        with (ROOT / "results" / "metrics" / filename).open(
            "r", encoding="utf-8"
        ) as stream:
            metrics = json.load(stream)
        return metrics.get(section, metrics)
    except (OSError, ValueError):
        return {"available": False, "note": "Saved metric summary is unavailable."}


async def _read_optional(upload: UploadFile | None) -> tuple[bytes | None, str | None]:
    if upload is None:
        return None, None
    content, name = await read_image_upload(upload)
    return content, name


@router.post(
    "/analyze/text",
    response_model=AnalysisResponse,
    summary="Analyze a message for scam characteristics",
)
def analyze_text(body: TextRequest, request: Request) -> dict[str, Any]:
    if len(body.text) > 20_000:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "TEXT_TOO_LARGE",
                "message": "Text exceeds the 20,000 character limit.",
            },
        )
    result = _model(request, "scam").predict(body.text)
    return _response({"text": result})


@router.post(
    "/analyze/email",
    response_model=AnalysisResponse,
    summary="Analyze pasted email headers and body",
)
def analyze_email(body: EmailRequest, request: Request) -> dict[str, Any]:
    if len(body.text) > 20_000:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "TEXT_TOO_LARGE",
                "message": "Email text exceeds the 20,000 character limit.",
            },
        )
    result = _pipeline(request).analyze_email(body.text)
    return _response(result)


@router.post(
    "/analyze/url",
    response_model=AnalysisResponse,
    summary="Estimate phishing indicators in a URL",
)
def analyze_url(body: URLRequest, request: Request) -> dict[str, Any]:
    return _response({"url": _model(request, "url").predict(body.url)})


@router.post(
    "/analyze/image",
    response_model=AnalysisResponse,
    summary="Estimate AI image and manipulation indicators",
)
async def analyze_image(
    request: Request, file: UploadFile = File(...)
) -> dict[str, Any]:
    image_bytes, _safe_filename = await read_image_upload(file)
    image = await run_in_threadpool(_model(request, "ai_image").predict, image_bytes)
    forensic = await run_in_threadpool(analyze_forensics, image_bytes)
    return _response({"image": image, "forensics": forensic})


@router.post(
    "/analyze/screenshot",
    response_model=AnalysisResponse,
    summary="OCR and analyze a screenshot",
)
async def analyze_screenshot(
    request: Request, file: UploadFile = File(...)
) -> dict[str, Any]:
    image_bytes, _safe_filename = await read_image_upload(file)
    pipeline = _pipeline(request)
    result = await run_in_threadpool(pipeline.analyze_screenshot, image_bytes)
    return _response(result)


@router.post(
    "/analyze/combined",
    response_model=AnalysisResponse,
    summary="Analyze any combination of text, URL, image, and screenshot",
)
async def analyze_combined(
    request: Request,
    text: str | None = Form(default=None, max_length=20_000),
    url: str | None = Form(default=None, max_length=8_000),
    image: UploadFile | None = File(default=None),
    screenshot: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    if not any((text and text.strip(), url and url.strip(), image, screenshot)):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "EMPTY_ANALYSIS",
                "message": "Provide at least one text, URL, image, or screenshot input.",
            },
        )
    analysis: dict[str, Any] = {}
    if text and text.strip():
        analysis["text"] = await run_in_threadpool(
            _model(request, "scam").predict, text
        )
    if url and url.strip():
        analysis["url"] = await run_in_threadpool(_model(request, "url").predict, url)
    image_bytes, _ = await _read_optional(image)
    if image_bytes is not None:
        analysis["image"] = await run_in_threadpool(
            _model(request, "ai_image").predict, image_bytes
        )
        analysis["forensics"] = await run_in_threadpool(analyze_forensics, image_bytes)
    screenshot_bytes, _ = await _read_optional(screenshot)
    if screenshot_bytes is not None:
        pipeline = _pipeline(request)
        analysis["screenshot"] = await run_in_threadpool(
            pipeline.analyze_screenshot, screenshot_bytes
        )
    return _response(analysis)


@router.get("/health", summary="Backend and local model readiness")
def health(request: Request) -> dict[str, Any]:
    models = request.app.state.registry.status()
    return {
        "status": "healthy"
        if all(item["available"] for item in models.values())
        else "degraded",
        "api_version": "v1",
        "models": models,
    }


@router.get("/models", summary="Model versions, saved metrics, and limitations")
def models(request: Request) -> dict[str, Any]:
    status = request.app.state.registry.status()
    return {
        "models": {
            "scam": {
                **status.get("scam", {}),
                "version": "tfidf-linear-svm;category-tfidf-logreg",
                "metrics": _metrics_summary("nlp_metrics.json", "selected_model"),
                "limitations": [
                    "Categories use rule-assisted labels.",
                    "Source-mixed split; future campaign performance may differ.",
                    "English-centric model; language coverage is limited.",
                ],
            },
            "url": {
                **status.get("url", {}),
                "version": "xgboost-2.1.4-calibrated",
                "metrics": _metrics_summary("url_metrics.json", "selected"),
                "limitations": [
                    "Offline lexical/structural features only; no live network checks.",
                    "Static corpus labels may be noisy or stale.",
                ],
            },
            "ai_image": {
                **status.get("ai_image", {}),
                "version": "efficientnet-b0-task5",
                "metrics": {
                    "in_distribution": _metrics_summary(
                        "image_metrics.json", "in_distribution"
                    ),
                    "cross_generator": _metrics_summary(
                        "image_metrics.json", "cross_generator"
                    ),
                },
                "limitations": [
                    "Held-out generator performance degrades materially.",
                    "Probabilistic visual assessment, not forensic certification.",
                ],
            },
            "manipulation": {
                "available": True,
                "version": "ela-noise-sift-orb-heuristics",
                "metrics": {"trained_classifier": False},
                "limitations": [
                    "Indicative, not conclusive.",
                    "No independent natural manipulation benchmark was available.",
                ],
            },
        }
    }


@router.post("/report/pdf", summary="Render a downloadable PDF of a completed analysis")
def report_pdf(body: PDFRequest) -> Response:
    pdf = render_pdf(body.result)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=content-risk-report.pdf"},
    )


@router.post("/history", summary="Explicitly save an analysis result")
def history_save(body: HistoryRequest) -> dict[str, Any]:
    return {"saved": True, **save_result(body.result)}


@router.delete("/history/{record_id}", summary="Delete an explicitly saved result")
def history_delete(record_id: int) -> dict[str, Any]:
    if not delete_result(record_id):
        raise HTTPException(
            status_code=404,
            detail={
                "code": "HISTORY_NOT_FOUND",
                "message": "Saved analysis record was not found.",
            },
        )
    return {"deleted": True, "id": record_id}
