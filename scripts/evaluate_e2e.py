"""Run a deterministic 64-case combined pipeline evaluation against the live API."""

from __future__ import annotations

import csv
import io
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import httpx
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8000/api/v1"
SEED = 41
HIGH_LEVELS = {"Moderate", "High", "Very High"}


def screenshot(text: str, url: str | None = None, blur: bool = False) -> bytes:
    """Create a local synthetic chat screenshot, optionally blurred."""
    image = Image.new("RGB", (900, 500), "#F3F3F3")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.rectangle((45, 45, 855, 455), fill="#FFFFFF", outline="#0A0A0A", width=3)
    draw.rectangle((45, 45, 855, 105), fill="#0A0A0A")
    draw.text((75, 70), "MESSAGE REVIEW / SYNTHETIC FIXTURE", fill="#FFFFFF", font=font)
    y = 150
    for line in text.splitlines():
        draw.text((80, y), line[:100], fill="#0A0A0A", font=font)
        y += 36
    if url:
        draw.text((80, min(y + 10, 405)), url[:100], fill="#B8330A", font=font)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(radius=2.4))
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def image_bytes(path: Path, quality: int | None = None) -> tuple[bytes, str, str]:
    """Read a curated held-out image and optionally produce a compressed JPEG."""
    content = path.read_bytes()
    if quality is None:
        return content, path.name, "image/jpeg"
    with Image.open(io.BytesIO(content)) as source:
        output = io.BytesIO()
        source.convert("RGB").save(output, format="JPEG", quality=quality, optimize=True)
    return output.getvalue(), f"compressed-{path.stem}.jpg", "image/jpeg"


def build_cases() -> list[dict[str, Any]]:
    """Build balanced message, URL, image, screenshot and edge-case scenarios."""
    rng = random.Random(SEED)
    manifest = pd.read_csv(ROOT / "results/tables/image_manifest.csv")
    held_out = manifest[manifest["split"] == "test"]
    real_rows = held_out[held_out["label"] == "real"].sample(
        n=8, random_state=SEED
    )
    ai_rows = held_out[held_out["label"] == "ai"].sample(n=8, random_state=SEED + 1)
    real_paths = [ROOT / value for value in real_rows["path"].tolist()]
    ai_paths = [ROOT / value for value in ai_rows["path"].tolist()]
    cases: list[dict[str, Any]] = []

    def add(case_id: str, kind: str, expected: int, **values: Any) -> None:
        cases.append(
            {
                "scenario_id": case_id,
                "input_type": kind,
                "expected_risk": expected,
                **values,
            }
        )

    scam_texts = [
        "Your bank account is suspended. Reply with your OTP now to restore access.",
        "Congratulations, you won a prize. Pay the release fee today to claim it.",
        "Urgent: verify your password using this link or your account will close.",
        "Your parcel is held. Send your card details and PIN to release delivery.",
        "We detected unusual activity. Share the one-time code with our support agent.",
        "Final notice: transfer the outstanding fee now to avoid account suspension.",
        "You have been selected for a cash reward. Provide your bank login to receive it.",
        "Tax refund pending. Confirm your identity and OTP immediately.",
        "Your wallet is locked. Send your recovery phrase to restore access.",
        "Payment failed. Verify your account credentials to prevent service closure.",
    ]
    safe_texts = [
        "The team meeting has moved to Thursday at 10:30. The calendar invite is updated.",
        "Your library book is due next week. Reply if you need help renewing it.",
        "Thanks for your order. The receipt is available in your account history.",
        "The office will close at 4 pm on Friday for scheduled maintenance.",
        "Your appointment is confirmed for Tuesday. Call the clinic if you need to reschedule.",
        "The monthly statement is ready in the official banking app. No reply is needed.",
        "The package is scheduled for delivery tomorrow. No action is required.",
        "Your class notes are in the shared folder. See you in the afternoon.",
        "The service will be unavailable for maintenance from 1 to 2 am tonight.",
        "Thank you for contacting support. We will respond during business hours.",
    ]
    for index, value in enumerate(scam_texts, 1):
        add(f"E2E-{len(cases)+1:03d}", "scam_text", 1, text=value)
    for value in safe_texts:
        add(f"E2E-{len(cases)+1:03d}", "legitimate_text", 0, text=value)

    phishing_urls = [
        "http://secure-bank-login.example.test/verify-account",
        "http://account-support-wallet.example.test/session/confirm",
        "http://delivery-fee-claim.example.test/track/parcel",
        "http://login-verify-payment.example.test/update?account=1",
        "http://identity-check-prize.example.test/claim/reward",
        "http://password-reset-security.example.test/auth/continue",
    ]
    benign_urls = [
        "https://www.wikipedia.org/wiki/Computer_security",
        "https://www.python.org/downloads/",
        "https://www.mozilla.org/en-US/firefox/",
        "https://www.openstreetmap.org/",
        "https://www.w3.org/standards/",
        "https://www.loc.gov/",
    ]
    for value in phishing_urls:
        add(f"E2E-{len(cases)+1:03d}", "phishing_url", 1, url=value)
    for value in benign_urls:
        add(f"E2E-{len(cases)+1:03d}", "legitimate_url", 0, url=value)

    for path in ai_paths:
        content, filename, media = image_bytes(path)
        add(
            f"E2E-{len(cases)+1:03d}",
            "ai_image_only",
            1,
            image=(content, filename, media),
        )
    for path in real_paths:
        content, filename, media = image_bytes(path)
        add(
            f"E2E-{len(cases)+1:03d}",
            "real_image_only",
            0,
            image=(content, filename, media),
        )

    for index in range(8):
        risky = index < 6
        text = scam_texts[index] if risky else safe_texts[index]
        url = phishing_urls[index % len(phishing_urls)] if risky else benign_urls[index % len(benign_urls)]
        source_path = ai_paths[index] if risky else real_paths[index]
        raw_image, filename, media = image_bytes(source_path)
        shot = screenshot(text, url)
        add(
            f"E2E-{len(cases)+1:03d}",
            "combined_mixed_screenshot",
            int(risky),
            text=text,
            url=url,
            image=(raw_image, filename, media),
            screenshot=(shot, f"mixed-{index+1}.png", "image/png"),
        )

    for index in range(4):
        text = safe_texts[index]
        add(
            f"E2E-{len(cases)+1:03d}",
            "legitimate_screenshot",
            0,
            screenshot=(screenshot(text), f"legit-{index+1}.png", "image/png"),
        )

    blurry_text = scam_texts[0]
    add(
        f"E2E-{len(cases)+1:03d}",
        "blurry_scam_screenshot",
        1,
        screenshot=(
            screenshot(blurry_text, blur=True),
            "blurry-scam.png",
            "image/png",
        ),
    )
    add(
        f"E2E-{len(cases)+1:03d}",
        "non_english_text",
        0,
        text="کل کی ملاقات دوپہر تین بجے ہے۔ براہ کرم وقت پر پہنچیں۔",
    )
    for expected, path in ((1, ai_paths[0]), (0, real_paths[0])):
        content, filename, media = image_bytes(path, quality=18)
        add(
            f"E2E-{len(cases)+1:03d}",
            "compressed_image",
            expected,
            image=(content, filename, media),
        )

    rng.shuffle(cases)
    return cases


def request_case(client: httpx.Client, case: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Send one scenario through its corresponding versioned API route."""
    kind = case["input_type"]
    if kind in {"scam_text", "legitimate_text", "non_english_text"}:
        response = client.post("/analyze/text", json={"text": case["text"]})
    elif kind in {"phishing_url", "legitimate_url"}:
        response = client.post("/analyze/url", json={"url": case["url"]})
    elif kind in {"ai_image_only", "real_image_only", "compressed_image"}:
        response = client.post(
            "/analyze/image",
            files={"file": (case["image"][1], case["image"][0], case["image"][2])},
        )
    elif kind in {"legitimate_screenshot", "blurry_scam_screenshot"}:
        response = client.post(
            "/analyze/screenshot",
            files={"file": (case["screenshot"][1], case["screenshot"][0], case["screenshot"][2])},
        )
    else:
        files = {
            "image": (case["image"][1], case["image"][0], case["image"][2]),
            "screenshot": (case["screenshot"][1], case["screenshot"][0], case["screenshot"][2]),
        }
        response = client.post(
            "/analyze/combined",
            data={"text": case["text"], "url": case["url"]},
            files=files,
        )
    return response.status_code, response.json()


def main() -> dict[str, Any]:
    """Execute every case, save row-level results, summary metrics and figures."""
    cases = build_cases()
    rows: list[dict[str, Any]] = []
    with httpx.Client(base_url=BASE_URL, timeout=180) as client:
        for index, case in enumerate(cases, 1):
            started = time.perf_counter()
            row: dict[str, Any] = {
                "scenario_id": case["scenario_id"],
                "input_type": case["input_type"],
                "expected_risk": "elevated" if case["expected_risk"] else "lower",
                "http_status": "",
                "overall_score": "",
                "actual_risk_level": "",
                "predicted_risk": "",
                "latency_ms": "",
                "status": "ERROR",
                "error": "",
            }
            try:
                status, body = request_case(client, case)
                row["http_status"] = status
                row["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
                if status != 200:
                    row["error"] = body.get("error", body.get("detail", "HTTP error"))
                else:
                    risk = body["risk_assessment"]
                    level = str(risk["level"])
                    row["overall_score"] = risk["overall_score"]
                    row["actual_risk_level"] = level
                    row["predicted_risk"] = "elevated" if level in HIGH_LEVELS else "lower"
                    row["status"] = "PASS"
            except Exception as exc:  # Save failed cases as observed, never hide them.
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            print(f"[{index:02d}/{len(cases)}] {row['scenario_id']} {row['input_type']} {row['status']}", flush=True)

    successful = [row for row in rows if row["status"] == "PASS"]
    truth = [int(row["expected_risk"] == "elevated") for row in successful]
    predicted = [int(row["predicted_risk"] == "elevated") for row in successful]
    matrix = confusion_matrix(truth, predicted, labels=[0, 1]) if successful else [[0, 0], [0, 0]]
    summary = {
        "case_count": len(rows),
        "completed_cases": len(successful),
        "failed_cases": len(rows) - len(successful),
        "seed": SEED,
        "case_source": "Synthetic messages/screenshots and labeled images from the held-out test partition; phishing/benign URLs are fixed synthetic examples.",
        "classification": "Elevated means API risk level Moderate/High/Very High (overall score > 40); lower means Very Low/Low.",
        "accuracy": accuracy_score(truth, predicted) if successful else 0.0,
        "macro_f1": f1_score(truth, predicted, average="macro", zero_division=0) if successful else 0.0,
        "risk_f1": f1_score(truth, predicted, pos_label=1, zero_division=0) if successful else 0.0,
        "confusion_matrix_labels": ["lower", "elevated"],
        "confusion_matrix": matrix.tolist(),
        "mean_latency_ms": statistics.fmean(float(row["latency_ms"]) for row in successful) if successful else None,
        "note": "End-to-end local API scenario evaluation, not an independent population validation. Source image labels follow the saved held-out image manifest.",
    }
    tables = ROOT / "results/tables"
    metrics = ROOT / "results/metrics"
    figures = ROOT / "results/figures"
    for folder in (tables, metrics, figures):
        folder.mkdir(parents=True, exist_ok=True)
    fields = ["scenario_id", "input_type", "expected_risk", "http_status", "overall_score", "actual_risk_level", "predicted_risk", "latency_ms", "status", "error"]
    with (tables / "e2e_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (metrics / "e2e_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, cmap=ListedColormap(["#F3F3F3", "#E8420F"]))
    plt.xticks([0, 1], ["Lower", "Elevated"])
    plt.yticks([0, 1], ["Lower", "Elevated"])
    plt.xlabel("Predicted overall risk")
    plt.ylabel("Expected overall risk")
    plt.title(f"End-to-end risk confusion matrix (n={len(successful)})")
    for row_index in range(2):
        for column_index in range(2):
            plt.text(column_index, row_index, str(matrix[row_index][column_index]), ha="center", va="center", color="#0A0A0A", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures / "e2e_confusion_matrix.png", dpi=180)
    plt.close()
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
