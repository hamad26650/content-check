"""Acquire phishing and benign URLs and assign domain-disjoint splits."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pandas as pd
import tldextract

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "urls"
OUTPUT = ROOT / "data" / "processed" / "urls.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
PHISHTANK_URL = "https://data.phishtank.com/data/online-valid.csv"
TRANCO_ID = "K9Z7W"
TRANCO_URL = f"https://tranco-list.eu/download/{TRANCO_ID}/1000000"
EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), fallback_to_snapshot=True, include_psl_private_domains=True)


def fetch(url: str, destination: Path, allow_failure: bool = False) -> bool:
    """Fetch one public source; preserve successful bytes for reproducibility."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size:
        if destination.suffix.casefold() != ".zip":
            return True
        try:
            with zipfile.ZipFile(destination) as archive:
                if archive.testzip() is None:
                    return True
        except (OSError, zipfile.BadZipFile):
            destination.unlink(missing_ok=True)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "content-authenticity-research/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, destination.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        return True
    except (OSError, TimeoutError):
        destination.unlink(missing_ok=True)
        if allow_failure:
            return False
        raise


def normalize_url(value: str) -> str | None:
    """Canonicalize an HTTP(S) URL while discarding fragments and tracking keys."""
    value = value.strip().strip("\"'<> ")
    if not value or len(value) > 4096:
        return None
    if not re.match(r"^https?://", value, flags=re.I):
        value = "http://" + value
    try:
        parts = urlsplit(value)
        hostname = (parts.hostname or "").rstrip(".").encode("idna").decode("ascii").lower()
        if not hostname or "." not in hostname and hostname != "localhost":
            return None
        if any(character.isspace() for character in hostname):
            return None
        try:
            port = parts.port
        except ValueError:
            return None
        netloc = hostname if port is None else f"{hostname}:{port}"
        path = re.sub(r"/{2,}", "/", parts.path or "/")
        query_parts = [part for part in parts.query.split("&") if part and not part.casefold().startswith(("utm_", "fbclid=", "gclid="))]
        query = "&".join(sorted(query_parts))
        normalized = urlunsplit((parts.scheme.lower(), netloc, path, query, ""))
        return normalized if len(normalized) <= 2048 else None
    except (UnicodeError, ValueError):
        return None


def registered_domain(url: str) -> str:
    """Extract the registrable domain using the bundled public suffix snapshot."""
    hostname = urlsplit(url).hostname or ""
    extracted = EXTRACT(hostname)
    domain = f"{extracted.domain}.{extracted.suffix}" if extracted.suffix else hostname
    return domain.lower()


def split_for_domain(domain: str) -> str:
    """Assign a stable, deterministic domain-level split."""
    value = int(hashlib.sha256(domain.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if value < 0.2 else "train"


def load_uci(path: Path) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as archive:
        csv_name = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        frame = pd.read_csv(io.BytesIO(archive.read(csv_name)))
    if "URL" not in frame or "label" not in frame:
        raise ValueError(f"Unexpected UCI columns in {csv_name}: {list(frame.columns)}")
    rows: list[dict[str, str]] = []
    for raw_url, raw_label in zip(frame["URL"], frame["label"], strict=True):
        url = normalize_url(str(raw_url))
        if url:
            rows.append({"url": url, "binary_label": "legit" if int(raw_label) == 1 else "phishing", "source": "uci_phiusiil"})
    return rows


def load_phishtank(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        for raw_row in csv.DictReader(stream):
            if raw_row.get("verified", "").casefold() != "yes" or raw_row.get("online", "").casefold() != "yes":
                continue
            url = normalize_url(raw_row.get("url", ""))
            if url:
                rows.append({"url": url, "binary_label": "phishing", "source": "phishtank_online_verified"})
    return rows


def load_tranco(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            fields = line.strip().split(",", maxsplit=1)
            if len(fields) != 2:
                continue
            url = normalize_url(f"https://{fields[1]}/")
            if url:
                rows.append({"url": url, "binary_label": "legit", "source": f"tranco_{TRANCO_ID}"})
            if len(rows) >= 10_000:
                break
    return rows


def main() -> None:
    """Download, normalize, de-duplicate and split URL records by domain."""
    uci_path = RAW / "phiusiil.zip"
    phishtank_path = RAW / "phishtank_online_valid.csv"
    tranco_path = RAW / f"tranco_{TRANCO_ID}.csv"
    fetch(UCI_URL, uci_path)
    phishtank_accessible = fetch(PHISHTANK_URL, phishtank_path, allow_failure=True)
    fetch(TRANCO_URL, tranco_path)
    rows = load_uci(uci_path) + load_tranco(tranco_path)
    if phishtank_accessible:
        rows.extend(load_phishtank(phishtank_path))
    unique: dict[str, dict[str, str]] = {}
    for row in rows:
        unique.setdefault(row["url"], row)
    prepared = []
    for row in unique.values():
        domain = registered_domain(row["url"])
        prepared.append({**row, "registered_domain": domain, "split": split_for_domain(domain), "url_length": str(len(row["url"]))})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["url", "binary_label", "source", "registered_domain", "split", "url_length"]
    with OUTPUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(prepared)
    report = {"date_downloaded": date.today().isoformat(), "phishtank_accessible": phishtank_accessible, "rows": len(prepared), "class_split_counts": {split: dict(Counter(row["binary_label"] for row in prepared if row["split"] == split)) for split in ("train", "test")}, "registered_domains": len({row["registered_domain"] for row in prepared})}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
