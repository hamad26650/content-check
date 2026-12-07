"""Reusable evaluation of screenshot OCR and routing behavior."""

from __future__ import annotations
import csv
import json
import re
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
from ml.screenshot_pipeline import ScreenshotPipeline, extract_urls
from report.palette import PALETTE

ROOT = Path(__file__).resolve().parents[1]


def _error_rate(reference: str, hypothesis: str, unit: str = "word") -> float:
    a = list(reference) if unit == "character" else reference.split()
    b = list(hypothesis) if unit == "character" else hypothesis.split()
    row = list(range(len(b) + 1))
    for i, word in enumerate(a, 1):
        nxt = [i]
        for j, pred in enumerate(b, 1):
            nxt.append(
                min(
                    nxt[-1] + 1,
                    row[j] + 1,
                    row[j - 1] + (word.casefold() != pred.casefold()),
                )
            )
        row = nxt
    return row[-1] / max(1, len(a))


def main(limit: int = 24) -> dict[str, object]:
    manifest = ROOT / "results/tables/screenshot_manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:limit]
    pipeline = ScreenshotPipeline()
    records = []
    actual_total = 0
    predicted_total = 0
    matched_total = 0
    for i, row in enumerate(rows):
        path = ROOT / row["path"]
        with Image.open(path) as src:
            image = src.convert("RGB")
        variant = "clear"
        if i % 3 == 1:
            image = image.filter(ImageFilter.GaussianBlur(1.2))
            variant = "blurred"
        elif i % 3 == 2:
            image = image.rotate(2, expand=True, fillcolor="white")
            variant = "rotated"
        data = __import__("io").BytesIO()
        image.save(data, "PNG")
        result = pipeline.analyze_screenshot(data.getvalue(), run_forensics=False)
        reference = (row["text"] + (" " + row["url"] if row["url"] else "")).strip()
        observed = result["ocr"]["text"]
        observed = re.sub(
            r"(?im)^\s*(?:Messages|Mobile message|Inbox|Reference\s*\d+|Unknown sender|Service notice|Example content for interface and OCR testing|Subject: Message update|From: Service notifications)\s*$\n?",
            "",
            observed,
        ).strip()
        cer = _error_rate(reference, observed, unit="character")
        wer = _error_rate(reference, observed)
        actual = {v["normalized"].casefold() for v in extract_urls(reference)}
        predicted = {v["url"].casefold() for v in result["urls"]}
        actual_total += len(actual)
        predicted_total += len(predicted)
        matched_total += len(actual & predicted)
        precision = (
            len(actual & predicted) / len(predicted) if predicted else float(not actual)
        )
        recall = (
            len(actual & predicted) / len(actual) if actual else float(not predicted)
        )
        records.append(
            {
                "path": row["path"],
                "variant": variant,
                "cer": cer,
                "wer": wer,
                "url_precision": precision,
                "url_recall": recall,
                "ocr_confidence": result["ocr"]["average_confidence"],
                "text_routed": result["message_assessment"] is not None,
                "url_routed": bool(result["urls"]),
                "pipeline_success": bool(result["ocr"]["text"]),
                "image_regions": result["embedded_image_regions"],
            }
        )
    table = ROOT / "results/tables/screenshot_pipeline_eval.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    import numpy as np

    summary = {
        "fixture_count": len(records),
        "synthetic_only": True,
        "cer_mean": float(np.mean([r["cer"] for r in records])),
        "wer_mean": float(np.mean([r["wer"] for r in records])),
        "url_positive_fixtures": sum(bool(row["url"]) for row in rows),
        "url_reference_count": actual_total,
        "url_predicted_count": predicted_total,
        "url_precision": matched_total / predicted_total if predicted_total else 1.0,
        "url_recall": matched_total / actual_total if actual_total else 1.0,
        "pipeline_success_rate": float(
            np.mean([r["pipeline_success"] for r in records])
        ),
        "by_variant": {
            k: {"cer": float(np.mean([r["cer"] for r in records if r["variant"] == k]))}
            for k in {r["variant"] for r in records}
        },
    }
    target = ROOT / "results/metrics/screenshot_pipeline_metrics.json"
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figures = ROOT / "results/figures"
    figures.mkdir(parents=True, exist_ok=True)
    variants = ["clear", "blurred", "rotated"]
    values = [summary["by_variant"].get(v, {}).get("cer", 0) for v in variants]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(
        variants, values, color=[PALETTE["ink"], PALETTE["primary"], PALETTE["pressed"]]
    )
    ax.set_ylabel("Character error rate")
    ax.set_title("Synthetic screenshot OCR error by variant")
    fig.tight_layout()
    fig.savefig(figures / "screenshot_ocr_blur.png", dpi=300, facecolor="white")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(
        ["Text routed", "URL routed", "OCR succeeded"],
        [
            np.mean([r["text_routed"] for r in records]),
            np.mean([r["url_routed"] for r in records]),
            summary["pipeline_success_rate"],
        ],
        color=[PALETTE["ink"], PALETTE["primary"], PALETTE["pressed"]],
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Success rate")
    ax.set_title("Synthetic screenshot pipeline routing")
    fig.tight_layout()
    fig.savefig(figures / "screenshot_pipeline_success.png", dpi=300, facecolor="white")
    plt.close(fig)
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
