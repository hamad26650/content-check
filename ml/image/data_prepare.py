"""Prepare a balanced, cross-generator subset of Tiny GenImage."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import urllib.parse
import time
import urllib.request
from urllib.error import HTTPError
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "TheKernel01/Tiny-GenImage"
OUTPUT = ROOT / "data" / "processed" / "image_manifest.csv"
TABLE_OUTPUT = ROOT / "results" / "tables" / "image_manifest.csv"
TRAIN_GENERATORS = ("ADM", "BigGAN", "GLIDE")
HELD_OUT_GENERATOR = "Midjourney"
LIMITS = {"train_real": 1_200, "train_ai_per_generator": 400, "test_real": 300, "test_ai": 300}
FIELDS = ["path", "label", "generator", "subject_category", "source", "split", "source_sha256", "width", "height"]
DATASET_FEATURES: dict[str, Any] = {}
API_ROOT = "https://datasets-server.huggingface.co"


def class_name(features: Any, key: str, value: Any) -> str:
    feature = features[key]
    label_names = feature.get("type", {}).get("names") if isinstance(feature, dict) else None
    return str(label_names[value]) if label_names and isinstance(value, int) else str(value)


def image_bytes(value: dict[str, Any]) -> bytes:
    if value.get("bytes") is not None:
        return value["bytes"]
    if value.get("src"):
        request = urllib.request.Request(value["src"], headers={"User-Agent": "content-authenticity-research/1.0"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    return response.read()
            except HTTPError as error:
                if error.code != 429 or attempt == 4:
                    raise
                time.sleep(15 * (attempt + 1))
    image_path = value.get("path")
    if image_path and Path(image_path).is_file():
        return Path(image_path).read_bytes()
    raise ValueError("Image record has no accessible bytes.")


def accept_record(row: dict[str, Any], split_name: str, seen_hashes: set[str], rows: list[dict[str, str]], counts: Counter[str]) -> None:
    generator = class_name(DATASET_FEATURES, "generator", row["generator"])
    label = class_name(DATASET_FEATURES, "label", row["label"]).casefold()
    if label in {"fake", "ai", "generated"}:
        label = "ai"
    elif label in {"real", "nature", "natural"}:
        label = "real"
    else:
        return
    if split_name == "train":
        if label == "ai" and generator not in TRAIN_GENERATORS:
            return
        if label == "real" and counts["train_real"] >= LIMITS["train_real"]:
            return
        if label == "ai" and counts[f"train_ai_{generator}"] >= LIMITS["train_ai_per_generator"]:
            return
    else:
        if label == "ai" and generator != HELD_OUT_GENERATOR:
            return
        if label == "real" and counts["test_real"] >= LIMITS["test_real"]:
            return
        if label == "ai" and counts["test_ai"] >= LIMITS["test_ai"]:
            return
    try:
        source_bytes = image_bytes(row["image"])
        with Image.open(io.BytesIO(source_bytes)) as opened:
            opened.verify()
        with Image.open(io.BytesIO(source_bytes)) as opened:
            width, height = opened.size
            if width < 64 or height < 64:
                counts["tiny"] += 1
                return
            rgb = opened.convert("RGB")
            output_buffer = io.BytesIO()
            rgb.save(output_buffer, format="JPEG", quality=92, optimize=True)
    except (UnidentifiedImageError, OSError, ValueError):
        counts["corrupt"] += 1
        return
    normalized_bytes = output_buffer.getvalue()
    digest = hashlib.sha256(normalized_bytes).hexdigest()
    if digest in seen_hashes:
        counts["duplicate"] += 1
        return
    seen_hashes.add(digest)
    subject = str(row.get("subject_category", row.get("category", "not_provided")))
    relative = Path("data") / "processed" / "images" / split_name / f"{label}_{generator.lower()}" / f"{digest[:20]}.jpg"
    destination = ROOT / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(normalized_bytes)
    rows.append({"path": relative.as_posix(), "label": label, "generator": "real" if label == "real" else generator, "subject_category": subject, "source": REPOSITORY, "split": split_name, "source_sha256": digest, "width": str(width), "height": str(height)})
    if split_name == "train":
        counts["train_real" if label == "real" else f"train_ai_{generator}"] += 1
    else:
        counts["test_real" if label == "real" else "test_ai"] += 1


def done(counts: Counter[str]) -> bool:
    train_ai = all(counts[f"train_ai_{generator}"] >= LIMITS["train_ai_per_generator"] for generator in TRAIN_GENERATORS)
    return train_ai and counts["train_real"] >= LIMITS["train_real"] and counts["test_real"] >= LIMITS["test_real"] and counts["test_ai"] >= LIMITS["test_ai"]


def write_manifest(rows: list[dict[str, str]]) -> None:
    for destination in (OUTPUT, TABLE_OUTPUT):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    """Stream image records, remove invalid/exact duplicates, and save a manifest."""
    global DATASET_FEATURES
    if OUTPUT.is_file():
        with OUTPUT.open("r", encoding="utf-8", newline="") as stream:
            existing_rows = list(csv.DictReader(stream))
        if len(existing_rows) == sum((LIMITS["train_real"], LIMITS["train_ai_per_generator"] * len(TRAIN_GENERATORS), LIMITS["test_real"], LIMITS["test_ai"])) and all((ROOT / row["path"]).is_file() for row in existing_rows):
            write_manifest(existing_rows)
            print(json.dumps({"selected_images": len(existing_rows), "manifest": str(TABLE_OUTPUT.relative_to(ROOT)), "resumed": "complete manifest"}))
            return
    manifests: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    train_root = ROOT / "data" / "processed" / "images" / "train"
    if train_root.exists():
        for path in sorted(train_root.glob("*/*.jpg")):
            parts = path.parent.name.split("_", maxsplit=1)
            if len(parts) != 2:
                continue
            label, generator_name = parts
            if label not in {"ai", "real"}:
                continue
            processed_bytes = path.read_bytes()
            digest = hashlib.sha256(processed_bytes).hexdigest()
            with Image.open(io.BytesIO(processed_bytes)) as opened:
                width, height = opened.size
            generator = "real" if label == "real" else next((name for name in TRAIN_GENERATORS if name.casefold() == generator_name.casefold()), generator_name)
            split = "train"
            seen_hashes.add(digest)
            manifests.append({"path": path.relative_to(ROOT).as_posix(), "label": label, "generator": generator, "subject_category": "not_provided", "source": REPOSITORY, "split": split, "source_sha256": digest, "width": str(width), "height": str(height)})
            counts["train_real" if label == "real" else f"train_ai_{generator}"] += 1
    for split_name in ("train", "validation"):
        if split_name == "train" and all(counts[f"train_ai_{generator}"] >= LIMITS["train_ai_per_generator"] for generator in TRAIN_GENERATORS) and counts["train_real"] >= LIMITS["train_real"]:
            continue
        query = urllib.parse.urlencode({"dataset": REPOSITORY, "config": "default", "split": split_name})
        info_request = urllib.request.Request(f"{API_ROOT}/first-rows?{query}", headers={"User-Agent": "content-authenticity-research/1.0"})
        with urllib.request.urlopen(info_request, timeout=60) as response:
            DATASET_FEATURES = {feature["name"]: feature for feature in json.loads(response.read().decode("utf-8"))["features"]}
        target_split = "train" if split_name == "train" else "test"
        total_name = "train_ai_adm" if target_split == "train" else "test_ai"
        offset = 0
        while not done(counts):
            rows_query = urllib.parse.urlencode({"dataset": REPOSITORY, "config": "default", "split": split_name, "offset": offset, "length": 100})
            rows_request = urllib.request.Request(f"{API_ROOT}/rows?{rows_query}", headers={"User-Agent": "content-authenticity-research/1.0"})
            with urllib.request.urlopen(rows_request, timeout=90) as response:
                page = json.loads(response.read().decode("utf-8"))
            page_rows = page.get("rows", [])
            if not page_rows:
                break
            for item in page_rows:
                accept_record(item["row"], target_split, seen_hashes, manifests, counts)
            if done(counts):
                break
            offset += len(page_rows)
            print(json.dumps({"source_split": split_name, "rows_scanned": offset, "selected": len(manifests), "progress_key": total_name}), flush=True)
    write_manifest(manifests)
    result = {"download_date": date.today().isoformat(), "source": REPOSITORY, "selected_images": len(manifests), "counts": dict(counts), "class_split": {split: dict(Counter(item["label"] for item in manifests if item["split"] == split)) for split in ("train", "test")}, "train_ai_generators": list(TRAIN_GENERATORS), "held_out_ai_generator": HELD_OUT_GENERATOR, "subset_reason": "No GPU and observed low bandwidth; 3,000 balanced images limit storage and preprocessing time", "manifest": str(TABLE_OUTPUT.relative_to(ROOT))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
