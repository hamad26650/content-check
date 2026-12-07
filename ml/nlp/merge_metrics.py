"""Merge the full-split DistilBERT evaluation into the comparison artifacts."""

from __future__ import annotations

import csv
import json

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

from ml.nlp.train import METRICS, ROOT, TABLES, FIGURES
from report.palette import PALETTE


def main() -> None:
    """Keep comparison JSON, CSV, and chart synchronized with both test runs."""
    main_path = METRICS / "nlp_metrics.json"
    transformer_path = METRICS / "nlp_transformer_metrics.json"
    main_result = json.loads(main_path.read_text(encoding="utf-8"))
    transformer = json.loads(transformer_path.read_text(encoding="utf-8"))
    main_result["transformer"] = {
        "name": transformer["model"],
        "binary_metrics": transformer["binary_metrics"],
        "category_metrics": transformer["category_metrics"],
        "device": transformer["device"],
        "epochs_run": transformer["epochs_run"],
        "artifact": transformer["artifact"],
    }
    main_path.write_text(
        json.dumps(main_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    table_path = TABLES / "nlp_model_comparison.csv"
    with table_path.open("r", encoding="utf-8", newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row["model"] != transformer["model"]
        ]
    metrics = transformer["binary_metrics"]
    rows.append(
        {
            "model": transformer["model"],
            **{
                key: str(metrics[key])
                for key in (
                    "accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                    "roc_auc",
                    "pr_auc",
                )
            },
        }
    )
    fields = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc",
        "pr_auc",
    ]
    with table_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    fig, axis = plt.subplots(figsize=(14, 6), facecolor=PALETTE["paper"])
    bars = axis.bar(
        [row["model"] for row in rows],
        [float(row["f1_macro"]) for row in rows],
        color=[
            PALETTE["primary"]
            if row["model"].endswith("isotonic-calibrated")
            else PALETTE["ink"]
            for row in rows
        ],
    )
    axis.bar_label(bars, fmt="%.3f", padding=3)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Macro F1")
    axis.set_title("NLP model comparison", loc="left", fontweight="bold")
    axis.tick_params(axis="x", rotation=30)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(PALETTE["grey_200"])
    axis.grid(axis="y", color=PALETTE["grey_200"])
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "nlp_model_comparison.png", dpi=300, facecolor=PALETTE["paper"]
    )
    plt.close(fig)
    print(
        json.dumps(
            {
                "comparison_rows": len(rows),
                "json": str(main_path.relative_to(ROOT)),
                "csv": str(table_path.relative_to(ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
