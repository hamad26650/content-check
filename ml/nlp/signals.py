"""Rule-based suspicious-signal spans for scam-message explanations."""

from __future__ import annotations

import re
from typing import TypedDict


class Signal(TypedDict):
    """A matched phrase with stable character offsets and an explanation."""

    type: str
    start: int
    end: int
    span: str
    reason: str


PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "urgency",
        re.compile(
            r"\b(?:urgent(?:ly)?|immediately|right now|act now|today only|within \d+ hours?|asap|hurry|last chance)\b",
            re.I,
        ),
        "Presses the reader to act quickly.",
    ),
    (
        "threat_or_suspension",
        re.compile(
            r"\b(?:account (?:will be|has been|is) suspended|suspend(?:ed|ing)? your account|account closure|legal action|arrest warrant|service will be blocked|deactivated)\b",
            re.I,
        ),
        "Threatens account access or other consequences.",
    ),
    (
        "money_request",
        re.compile(
            r"\b(?:send|pay|transfer|wire|deposit|refund|fee|payment|cash|gift cards?|crypto(?:currency)?|bitcoin)\b(?:\s+\w+){0,3}",
            re.I,
        ),
        "Mentions sending money, a payment, or a cash-like instrument.",
    ),
    (
        "credential_request",
        re.compile(
            r"\b(?:password|passcode|contrase(?:ñ|n)a|clave|login credentials|security code|one[- ]time (?:code|password)|otp|pin|\b2fa\b)\b",
            re.I,
        ),
        "Requests or mentions a password, OTP, PIN, or security code.",
    ),
    (
        "unrealistic_reward",
        re.compile(
            r"\b(?:you (?:have )?won|winner|guaranteed (?:profit|return)|free (?:gift|prize|money)|claim (?:your )?(?:prize|reward)|million[- ]dollar|risk[- ]free returns?)\b",
            re.I,
        ),
        "Offers a reward or return that may be unrealistic.",
    ),
    (
        "impersonation",
        re.compile(
            r"\b(?:\w+ bank|your bank|bank security|paypal|amazon|fedex|dhl|ups|usps|royal mail|courier|tax office|police department|customer support|help desk)\b",
            re.I,
        ),
        "Claims an association with a bank, courier, company, or authority.",
    ),
    (
        "link",
        re.compile(
            r"\b(?:https?://|www\.)[^\s<>]+|\b(?:[a-z0-9-]+\.)+(?:com|net|org|info|biz|xyz|co|io|app|site|top|uk|de|fr|ru|ca|au|me|cc|tv|ai|dev|tech|online|shop|store|click|cloud)(?:/[^\s<>]*)?",
            re.I,
        ),
        "Contains a link or domain; inspect it before opening.",
    ),
)


def detect_signals(text: str) -> list[Signal]:
    """Return every rule match as a source-text span with character offsets."""
    if not isinstance(text, str) or not text:
        return []
    results: list[Signal] = []
    for signal_type, pattern, reason in PATTERNS:
        for match in pattern.finditer(text):
            results.append(
                {
                    "type": signal_type,
                    "start": match.start(),
                    "end": match.end(),
                    "span": match.group(),
                    "reason": reason,
                }
            )
    return sorted(results, key=lambda item: (item["start"], item["end"], item["type"]))
