"""Generate synthetic chat, SMS, and email screenshots with ground truth."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "processed" / "screenshots"
MANIFEST = ROOT / "data" / "processed" / "screenshot_manifest.csv"
TABLE_MANIFEST = ROOT / "results" / "tables" / "screenshot_manifest.csv"
SCAM_MESSAGES = (
    ("Your parcel is waiting. Pay a small customs fee to reschedule delivery.", "delivery", "https://parcel-update.example.com/fee"),
    ("Your bank account will be locked today. Confirm your details to keep access.", "financial/banking", "https://secure-bank-check.example.com/login"),
    ("You won a prize draw. Pay a processing charge to claim your reward.", "prize/lottery", "https://claim-reward.example.com"),
    ("Remote job offer: earn a high weekly income after a refundable setup fee.", "job", "https://remote-careers.example.com/apply"),
    ("Guaranteed investment returns are available. Transfer funds to begin now.", "investment", "https://fast-invest.example.com/start"),
    ("Verify your account password and one-time code to prevent suspension.", "account-verification", "https://account-verify.example.com"),
    ("I am from support. Move your savings to this protected wallet immediately.", "impersonation", "https://support-check.example.com"),
    ("Unusual activity was detected. Sign in through this link to review it.", "phishing", "https://review-security.example.com"),
)
LEGIT_MESSAGES = (
    ("Your library book is due next week. Renew it from the library website.", "legitimate", ""),
    ("The team lunch is at noon. Please reply with your meal preference.", "legitimate", ""),
    ("Your parcel has been delivered to the front desk. No action is needed.", "legitimate", ""),
    ("Your monthly statement is ready in the bank app you already use.", "legitimate", ""),
    ("The community garden will be closed on Saturday for routine maintenance.", "legitimate", ""),
    ("Your appointment is confirmed for Tuesday. Call the published office number if needed.", "legitimate", ""),
    ("Thanks for attending the workshop. The notes are in the shared folder.", "legitimate", ""),
    ("Your order is ready for collection. Check the retailer app for store hours.", "legitimate", ""),
)
KINDS = ("chat", "sms", "email")


def fonts() -> tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    bold_path = Path("C:/Windows/Fonts/arialbd.ttf")
    if font_path.exists() and bold_path.exists():
        return ImageFont.truetype(str(font_path), 19), ImageFont.truetype(str(bold_path), 21), ImageFont.truetype(str(font_path), 15)
    return ImageFont.load_default(), ImageFont.load_default(), ImageFont.load_default()


def screenshot(path: Path, kind: str, text: str, url: str, index: int) -> None:
    image = Image.new("RGB", (720, 520), "#F3F3F3")
    draw = ImageDraw.Draw(image)
    body_font, title_font, small_font = fonts()
    draw.rectangle((0, 0, 720, 68), fill="#FFFFFF")
    draw.line((0, 67, 720, 67), fill="#D9D9D9", width=2)
    titles = {"chat": "Messages", "sms": "Mobile message", "email": "Inbox"}
    draw.text((24, 22), titles[kind], font=title_font, fill="#0A0A0A")
    draw.text((570, 28), f"Reference {index + 1:02d}", font=small_font, fill="#6B6B6B")
    if kind == "email":
        draw.rectangle((18, 88, 702, 475), fill="#FFFFFF", outline="#D9D9D9", width=2)
        draw.text((40, 110), "Subject: Message update", font=title_font, fill="#0A0A0A")
        draw.line((40, 148, 678, 148), fill="#D9D9D9", width=1)
        draw.text((40, 164), "From: Service notifications", font=small_font, fill="#6B6B6B")
        position = (40, 210)
        max_width = 630
    else:
        draw.rounded_rectangle((32, 100, 688, 462), radius=0, fill="#FFFFFF", outline="#D9D9D9", width=2)
        draw.text((54, 118), "Unknown sender" if index % 2 == 0 else "Service notice", font=title_font, fill="#0A0A0A")
        position = (58, 182)
        max_width = 590
    words = (text + (" " + url if url else "")).split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=body_font) > max_width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    y = position[1]
    bubble_color = "#F3F3F3" if index % 2 else "#FFFFFF"
    draw.rectangle((position[0] - 12, y - 10, position[0] + max_width + 12, min(448, y + 40 * len(lines))), fill=bubble_color, outline="#D9D9D9", width=1)
    for line in lines[:6]:
        draw.text((position[0], y), line, font=body_font, fill="#0A0A0A")
        y += 32
    draw.text((40, 480), "Example content for interface and OCR testing", font=small_font, fill="#6B6B6B")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)


def main() -> None:
    rng = random.Random(20261009)
    records: list[dict[str, str]] = []
    templates = [(False, message, category, url) for message, category, url in LEGIT_MESSAGES] + [(True, message, category, url) for message, category, url in SCAM_MESSAGES]
    for index in range(48):
        scam, template, category, url = templates[index % len(templates)]
        text = template
        if index >= len(templates):
            suffixes = (" Please check using the official app if unsure.", " Review the details before taking action.", " You can ignore this if it does not apply.")
            if index % 3 == 0:
                text += rng.choice(suffixes)
        kind = KINDS[index % len(KINDS)]
        image_path = OUTPUT_DIR / f"screen_{index + 1:03d}.png"
        screenshot(image_path, kind, text, url, index)
        record = {"path": image_path.relative_to(ROOT).as_posix(), "text": text, "url": url, "binary_label": "scam" if scam else "legit", "category": category, "layout": kind, "source": "synthetic_pil_screenshots"}
        records.append(record)
    fields = list(records[0])
    for destination in (MANIFEST, TABLE_MANIFEST):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps({"screenshots": len(records), "scam": sum(row["binary_label"] == "scam" for row in records), "legit": sum(row["binary_label"] == "legit" for row in records), "manifest": TABLE_MANIFEST.relative_to(ROOT).as_posix()}, indent=2))


if __name__ == "__main__":
    main()
