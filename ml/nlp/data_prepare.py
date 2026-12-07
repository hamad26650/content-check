"""Download licensed text sources and build a deduplicated scam corpus."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.request
import zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "text"
OUTPUT = ROOT / "data" / "processed" / "text_messages.csv"
SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
EMAIL_URL = "https://huggingface.co/datasets/ansulev/phishing-email-dataset/resolve/main/Phishing_Email.csv"
CATEGORY_URL = "https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset/resolve/main/data.json"
EMAIL_RE = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d(). -]{7,}\d)(?!\w)")
CATEGORY_TERMS: dict[str, tuple[str, ...]] = {
    "financial/banking": (
        "bank",
        "banking",
        "credit card",
        "debit card",
        "wire transfer",
        "account balance",
        "loan",
    ),
    "prize/lottery": (
        "lottery",
        "prize",
        "winner",
        "won",
        "winning",
        "sweepstakes",
        "claim your reward",
    ),
    "job": (
        "job offer",
        "work from home",
        "employment",
        "hiring",
        "recruit",
        "salary",
        "career opportunity",
    ),
    "investment": (
        "investment",
        "invest now",
        "crypto",
        "cryptocurrency",
        "bitcoin",
        "guaranteed return",
        "trading profit",
    ),
    "delivery": (
        "delivery",
        "parcel",
        "shipment",
        "customs fee",
        "package",
        "courier",
        "missed delivery",
    ),
    "impersonation": (
        "impersonat",
        "your son",
        "your daughter",
        "family emergency",
        "boss",
        "ceo",
        "police",
        "tax office",
    ),
    "account-verification": (
        "verify your account",
        "account verification",
        "confirm your password",
        "otp",
        "one-time passcode",
        "kyc",
        "suspended account",
    ),
}


def fetch(url: str, destination: Path) -> None:
    """Download a public source to the ignored raw-data directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size:
        return
    request = urllib.request.Request(
        url, headers={"User-Agent": "content-authenticity-research/1.0"}
    )
    with (
        urllib.request.urlopen(request, timeout=90) as response,
        destination.open("wb") as output,
    ):
        while chunk := response.read(1024 * 1024):
            output.write(chunk)


def normalize_text(text: str) -> str:
    """Remove transport leakage and personal contact details from message text."""
    text = EMAIL_RE.sub(" <email> ", text)
    text = PHONE_RE.sub(" <phone> ", text)
    text = re.sub(r"(?im)^(from|to|cc|bcc|return-path|message-id):.*$", " ", text)
    text = re.sub(r"(?im)^subject:\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def category_for(text: str, scam: bool) -> str:
    """Apply transparent keyword categories; uncertain spam defaults to other."""
    if not scam:
        return "legitimate"
    lowered = text.casefold()
    for category, terms in CATEGORY_TERMS.items():
        if any(term in lowered for term in terms):
            return category
    if re.search(r"https?://|www\.|login|sign in|password|credentials", lowered):
        return "phishing"
    return "other"


def simhash(text: str) -> int:
    """Compute a bounded stable word SimHash signature for near-duplicate checks."""
    tokens = re.findall(r"[a-z0-9]+", text[:800].casefold())[:160]
    if len(tokens) < 6:
        tokens.extend([f"shorttext_{index}" for index in range(6 - len(tokens))])
    shingles = set(tokens) | {" ".join(pair) for pair in zip(tokens, tokens[1:])}
    weights = [0] * 32
    for shingle in shingles:
        value = int.from_bytes(
            hashlib.blake2b(shingle.encode(), digest_size=4).digest(), "big"
        )
        for bit in range(32):
            weights[bit] += 1 if value >> bit & 1 else -1
    return sum(1 << bit for bit, weight in enumerate(weights) if weight >= 0)


def near_duplicate(signature: int, buckets: dict[tuple[int, int], list[int]]) -> bool:
    """Return true for signatures within two Hamming bits of an earlier row."""
    candidates: set[int] = set()
    for block in range(4):
        key = (block, (signature >> (block * 8)) & 0xFF)
        candidates.update(buckets.get(key, []))
    return any((signature ^ candidate).bit_count() <= 2 for candidate in candidates)


def add_bucket(
    signature: int, buckets: dict[tuple[int, int], list[int]], index: int
) -> None:
    for block in range(4):
        key = (block, (signature >> (block * 8)) & 0xFF)
        buckets[key].append(signature)


def language_of(text: str) -> str:
    latin = sum(character.isascii() and character.isalpha() for character in text)
    letters = sum(character.isalpha() for character in text)
    return "en" if letters and latin / letters >= 0.7 else "unknown"


def likely_roman_hindi(text: str) -> bool:
    """Identify likely code-mixed Roman Hindi without labelling it as Urdu."""
    words = set(re.findall(r"[a-z]+", text.casefold()))
    return (
        len(
            words.intersection(
                {
                    "hai",
                    "aap",
                    "karo",
                    "bhi",
                    "mein",
                    "ka",
                    "ki",
                    "ko",
                    "paise",
                    "bhejo",
                    "abhi",
                    "kripya",
                    "nahi",
                }
            )
        )
        >= 2
    )


def iter_rows() -> list[dict[str, Any]]:
    """Read the SMS and email files into the unified source schema."""
    sms_zip = RAW / "sms-spam-collection.zip"
    email_csv = RAW / "phishing-email.csv"
    category_json = RAW / "hinglish-scam-text.json"
    fetch(SMS_URL, sms_zip)
    fetch(EMAIL_URL, email_csv)
    fetch(CATEGORY_URL, category_json)
    rows: list[dict[str, Any]] = []
    csv.field_size_limit(20_000_000)
    with zipfile.ZipFile(sms_zip) as archive:
        member = next(
            name for name in archive.namelist() if name.endswith("SMSSpamCollection")
        )
        with archive.open(member) as stream:
            for line in stream.read().decode("utf-8", errors="replace").splitlines():
                label, separator, message = line.partition("\t")
                if not separator:
                    continue
                scam = label.strip().casefold() == "spam"
                text = normalize_text(message)
                rows.append(
                    {
                        "text": text,
                        "binary_label": "scam" if scam else "legit",
                        "category": category_for(text, scam),
                        "source": "uci_sms_spam_collection",
                        "language": language_of(text),
                    }
                )
    with email_csv.open(
        "r", encoding="utf-8-sig", errors="replace", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        for raw_row in reader:
            if len(raw_row.get("Email Text", "")) > 100_000:
                continue
            raw_text = raw_row.get("Email Text") or ""
            label = (raw_row.get("Email Type") or "").casefold()
            if label not in {"safe email", "phishing email"}:
                continue
            scam = label == "phishing email"
            text = normalize_text(raw_text)
            rows.append(
                {
                    "text": text,
                    "binary_label": "scam" if scam else "legit",
                    "category": category_for(text, scam),
                    "source": "hf_phishing_email_dataset",
                    "language": language_of(text),
                }
            )
    payload = json.loads(category_json.read_text(encoding="utf-8"))
    category_rows = payload["rows"] if isinstance(payload, dict) else payload
    for raw_row in category_rows:
        raw_text = str(raw_row.get("text", ""))
        if len(raw_text) > 100_000:
            continue
        text = normalize_text(raw_text)
        raw_label = str(raw_row.get("label", "")).casefold()
        if raw_label not in {
            "0",
            "1",
            "ham",
            "legit",
            "benign",
            "spam",
            "scam",
            "fraud",
        }:
            continue
        scam = raw_label in {"1", "spam", "scam", "fraud"}
        lang = "hi-Latn" if likely_roman_hindi(text) else language_of(text)
        rows.append(
            {
                "text": text,
                "binary_label": "scam" if scam else "legit",
                "category": category_for(text, scam),
                "source": "hf_hinglish_scam_text",
                "language": lang,
            }
        )
    return rows


def main() -> None:
    """Clean, deduplicate and save the prepared message corpus."""
    seen: set[str] = set()
    signatures: list[int] = []
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    output_rows: list[dict[str, str]] = []
    counters = {"empty_or_corrupt": 0, "exact_duplicates": 0, "near_duplicates": 0}
    for row in iter_rows():
        text = row["text"]
        if not text or len(text) < 3 or text.casefold() in {"null", "empty", "none"}:
            counters["empty_or_corrupt"] += 1
            continue
        exact_key = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
        if exact_key in seen:
            counters["exact_duplicates"] += 1
            continue
        seen.add(exact_key)
        signature = simhash(text)
        if near_duplicate(signature, buckets):
            counters["near_duplicates"] += 1
            continue
        signatures.append(signature)
        add_bucket(signature, buckets, len(signatures) - 1)
        output_rows.append(row)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["text", "binary_label", "category", "source", "language"],
        )
        writer.writeheader()
        writer.writerows(output_rows)
    print(
        json.dumps(
            {
                "date_downloaded": date.today().isoformat(),
                "rows": len(output_rows),
                **counters,
                "output": str(OUTPUT.relative_to(ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
