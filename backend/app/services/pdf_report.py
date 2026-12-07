"""Create a small downloadable PDF without persisting report inputs."""

from __future__ import annotations

import io
import json
from html import escape
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

PRIMARY = colors.HexColor("#E8420F")
INK = colors.HexColor("#0A0A0A")
GREY = colors.HexColor("#6B6B6B")


def render_pdf(result: dict[str, Any]) -> bytes:
    """Render only supplied analysis fields; content remains in process memory."""
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=letter, title="Content Risk Assessment"
    )
    styles = getSampleStyleSheet()
    styles["Title"].textColor = INK
    styles["Heading2"].textColor = PRIMARY
    story: list[Any] = [
        Paragraph("Digital Content Authenticity &amp; Scam Detection", styles["Title"]),
        Spacer(1, 12),
    ]
    risk = result.get("risk_assessment", {})
    if risk:
        story.extend(
            [
                Paragraph(
                    escape(
                        f"Overall risk: {risk.get('overall_score', 'Unavailable')} / 100 — {risk.get('level', 'Not assessed')}"
                    ),
                    styles["Heading2"],
                ),
                Paragraph(
                    escape(str(risk.get("wording", "Probabilistic assessment only."))),
                    styles["BodyText"],
                ),
                Spacer(1, 8),
            ]
        )
        for heading, field in (
            ("Recommendations", "recommendations"),
            ("Uncertainty notes", "uncertainty_notes"),
        ):
            values = risk.get(field, [])
            if values:
                story.append(Paragraph(heading, styles["Heading2"]))
                story.extend(
                    Paragraph("- " + escape(str(value)), styles["BodyText"])
                    for value in values
                )
    story.extend(
        [
            Spacer(1, 12),
            Paragraph(
                "Assessment uses local model estimates and is not proof of safety or wrongdoing.",
                styles["BodyText"],
            ),
        ]
    )
    detail = json.dumps(
        result.get("analysis", {}), ensure_ascii=False, indent=2, default=str
    )
    for line in detail.splitlines()[:120]:
        safe_line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        story.append(Paragraph(safe_line or " ", styles["Code"]))
    document.build(story)
    return buffer.getvalue()
