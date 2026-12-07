"""Compare fusion rules on a small, explicitly constructed labeled scenario set."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from backend.app.core.risk_engine import RiskEngine
from ml.image.predictor import ImagePredictor
from ml.nlp.predictor import ScamMessagePredictor
from ml.url.predictor import URLPredictor

ROOT = Path(__file__).resolve().parents[1]
SEED = 41


def _fusions(scores: dict[str, float], weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights[name] for name in scores)
    normalized = {name: weights[name] / total for name in scores}
    weighted = sum(scores[name] * normalized[name] for name in scores)
    noisy_or = 1 - __import__("math").prod(
        (1 - scores[name]) ** normalized[name] for name in scores
    )
    return {
        "weighted_average": weighted,
        "noisy_or": noisy_or,
        "maximum": max(scores.values()),
    }


def build_scenarios() -> list[dict[str, Any]]:
    """Select held-out source rows and combine them into known label profiles."""
    rng = random.Random(SEED)
    texts = pd.read_csv(ROOT / "results/tables/screenshot_manifest.csv").to_dict(
        "records"
    )
    urls = pd.read_csv(ROOT / "data/processed/urls.csv")
    urls = urls[urls["split"] == "test"].to_dict("records")
    images = pd.read_csv(ROOT / "results/tables/image_manifest.csv")
    images = images[images["split"] == "test"].to_dict("records")
    for records in (texts, urls, images):
        rng.shuffle(records)
    by_text = {
        label: [row for row in texts if row["binary_label"] == label]
        for label in ("scam", "legit")
    }
    by_url = {
        label: [row for row in urls if row["binary_label"] == label]
        for label in ("phishing", "legit")
    }
    by_image = {
        label: [row for row in images if row["label"] == label]
        for label in ("ai", "real")
    }
    profiles = [
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (1, 0, 0),
        (1, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0, 0, 1),
        (0, 0, 1),
        (1, 1, 0),
        (1, 1, 0),
        (1, 1, 0),
        (1, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 1),
    ]
    predictors = {
        "text": ScamMessagePredictor(explanation_samples=50),
        "url": URLPredictor(),
        "image": ImagePredictor(),
    }
    result = []
    counters = {"text": 0, "url": 0, "image": 0}
    for index, (scam_label, phishing_label, ai_label) in enumerate(profiles):
        text_row = by_text["scam" if scam_label else "legit"][
            counters["text"] % len(by_text["scam" if scam_label else "legit"])
        ]
        url_row = by_url["phishing" if phishing_label else "legit"][
            counters["url"] % len(by_url["phishing" if phishing_label else "legit"])
        ]
        image_row = by_image["ai" if ai_label else "real"][
            counters["image"] % len(by_image["ai" if ai_label else "real"])
        ]
        counters = {key: value + 1 for key, value in counters.items()}
        text_prediction = predictors["text"].predict(str(text_row["text"]))
        url_prediction = predictors["url"].predict(str(url_row["url"]))
        image_prediction = predictors["image"].predict(
            (ROOT / str(image_row["path"])).read_bytes()
        )
        scores = {
            "scam": float(text_prediction["scam_probability"]),
            "url": float(url_prediction["phishing_probability"]),
            "ai_image": float(image_prediction["ai_probability"]),
        }
        fusion = _fusions(scores, RiskEngine().weights)
        result.append(
            {
                "scenario_id": f"S{index + 1:02d}",
                "ground_truth_risk": int(
                    bool(scam_label or phishing_label or ai_label)
                ),
                "text_truth": scam_label,
                "url_truth": phishing_label,
                "image_truth": ai_label,
                **{f"{name}_probability": value for name, value in scores.items()},
                **{f"{name}_score": value for name, value in fusion.items()},
            }
        )
    return result


def evaluate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Calculate saved threshold and ranking metrics for the three fusion methods."""
    y_true = [int(row["ground_truth_risk"]) for row in rows]
    comparisons = []
    for method in ("weighted_average", "noisy_or", "maximum"):
        scores = [float(row[f"{method}_score"]) for row in rows]
        predicted = [int(score >= 0.5) for score in scores]
        comparisons.append(
            {
                "fusion": method,
                "accuracy": accuracy_score(y_true, predicted),
                "precision": precision_score(y_true, predicted, zero_division=0),
                "recall": recall_score(y_true, predicted, zero_division=0),
                "macro_f1": f1_score(
                    y_true, predicted, average="macro", zero_division=0
                ),
                "roc_auc": roc_auc_score(y_true, scores),
                "pr_auc": average_precision_score(y_true, scores),
                "brier": brier_score_loss(y_true, scores),
                "false_positives": sum(
                    pred == 1 and actual == 0
                    for pred, actual in zip(predicted, y_true, strict=True)
                ),
                "false_negatives": sum(
                    pred == 0 and actual == 1
                    for pred, actual in zip(predicted, y_true, strict=True)
                ),
                "threshold": 0.5,
                "support": len(rows),
            }
        )
    best = max(
        comparisons, key=lambda row: (row["macro_f1"], row["pr_auc"], -row["brier"])
    )
    return comparisons, {
        "selected_by": "macro-F1, then PR-AUC, then lower Brier score",
        "selected_fusion": best["fusion"],
        "scenario_count": len(rows),
        "risk_positive_count": sum(y_true),
        "risk_negative_count": len(y_true) - sum(y_true),
        "seed": SEED,
        "synthetic_scenario_experiment": True,
        "note": "Constructed combinations of measured local model outputs and source labels; small exploratory set, not an independent production validation sample.",
    }


def main() -> dict[str, Any]:
    """Run the constructed evaluation, save row-level scenarios and comparison metrics."""
    rows = build_scenarios()
    comparison, summary = evaluate(rows)
    table_dir = ROOT / "results/tables"
    metric_dir = ROOT / "results/metrics"
    table_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    with (table_dir / "risk_fusion_scenarios.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pd.DataFrame(comparison).to_csv(
        table_dir / "risk_fusion_comparison.csv", index=False
    )
    summary["comparison"] = comparison
    (metric_dir / "risk_fusion_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
