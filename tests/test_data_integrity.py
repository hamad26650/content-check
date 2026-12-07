"""Data integrity checks for prepared Task 2 manifests."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: str) -> list[dict[str, str]]:
    with (ROOT / path).open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_text_schema_labels_and_categories() -> None:
    rows = load("data/processed/text_messages.csv")
    allowed = {"phishing", "financial/banking", "prize/lottery", "job", "investment", "delivery", "impersonation", "account-verification", "other", "legitimate"}
    assert rows
    assert {"text", "binary_label", "category", "source", "language"} <= rows[0].keys()
    assert all(row["text"].strip() and row["binary_label"] in {"scam", "legit"} and row["category"] in allowed for row in rows)
    assert len({row["text"].casefold() for row in rows}) == len(rows)


def test_urls_are_normalized_and_registered_domains_do_not_cross_splits() -> None:
    rows = load("data/processed/urls.csv")
    train = {row["registered_domain"] for row in rows if row["split"] == "train"}
    test = {row["registered_domain"] for row in rows if row["split"] == "test"}
    assert rows
    assert not train.intersection(test)
    assert all(row["url"].startswith(("http://", "https://")) for row in rows)
    assert all(row["binary_label"] in {"phishing", "legit"} for row in rows)


def test_images_are_balanced_and_generator_is_held_out() -> None:
    rows = load("results/tables/image_manifest.csv")
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    train_generators = {row["generator"] for row in train if row["label"] == "ai"}
    test_generators = {row["generator"] for row in test if row["label"] == "ai"}
    train_hashes = {row["source_sha256"] for row in train}
    test_hashes = {row["source_sha256"] for row in test}
    assert len(rows) == 3_000
    assert {row["label"] for row in rows} == {"real", "ai"}
    assert train_generators == {"ADM", "BigGAN", "GLIDE"}
    assert test_generators == {"Midjourney"}
    assert not train_hashes.intersection(test_hashes)
    assert all((ROOT / row["path"]).is_file() for row in rows)


def test_synthetic_screenshots_have_text_url_ground_truth_and_files() -> None:
    rows = load("results/tables/screenshot_manifest.csv")
    assert len(rows) >= 40
    assert sum(row["binary_label"] == "scam" for row in rows) == sum(row["binary_label"] == "legit" for row in rows)
    assert all(row["text"].strip() and (ROOT / row["path"]).is_file() for row in rows)
    assert all(row["url"] == "" or ".example.com" in row["url"] for row in rows)


def test_manipulation_set_is_marked_evaluation_only_with_masks() -> None:
    rows = load("results/tables/manipulation_manifest.csv")
    assert len(rows) >= 40
    assert {row["manipulation"] for row in rows} == {"splice", "copy_move"}
    assert all(row["split"] == "evaluation_only" for row in rows)
    assert all((ROOT / row["path"]).is_file() and (ROOT / row["mask_path"]).is_file() for row in rows)
