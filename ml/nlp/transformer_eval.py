"""Evaluate the fine-tuned two-head DistilBERT on the full held-out split."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from ml.nlp.train import ROOT, binary_metrics, split_data
from ml.nlp.transformer_train import (
    ARTIFACT,
    BATCH_SIZE,
    MessageDataset,
    TwoHeadDistilBert,
)


def main() -> None:
    """Reload packaged weights and assess every row in the common test split."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    frame = pd.read_csv(ROOT / "data" / "processed" / "text_messages.csv").fillna("")
    frame["text"] = frame["text"].astype(str).str.slice(0, 4000)
    _, validation, test = split_data(frame)
    categories = sorted(
        str(value)
        for value in frame.loc[frame["binary_label"] == "scam", "category"].unique()
    )
    category_to_id = {name: index for index, name in enumerate(categories)}
    binary = [1 if label == "scam" else 0 for label in test["binary_label"]]
    category = [
        category_to_id[value] if label == "scam" else -100
        for value, label in zip(test["category"], test["binary_label"], strict=True)
    ]
    tokenizer = AutoTokenizer.from_pretrained(ARTIFACT / "tokenizer")
    dataset = MessageDataset(test["text"].tolist(), binary, category, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = TwoHeadDistilBert(
        "distilbert/distilbert-base-uncased",
        len(categories),
        encoder_path=str(ARTIFACT / "encoder"),
    )
    head_data = torch.load(ARTIFACT / "heads.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(head_data["head_state"], strict=False)
    model.to(device).eval()
    binary_true: list[int] = []
    binary_score: list[float] = []
    category_true: list[int] = []
    category_pred: list[int] = []
    category_probabilities: list[list[float]] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            binary_logits, category_logits = model(
                batch["input_ids"], batch["attention_mask"]
            )
            binary_true.extend(batch["binary_labels"].cpu().tolist())
            binary_score.extend(
                torch.softmax(binary_logits, dim=1)[:, 1].cpu().tolist()
            )
            scam_mask = batch["category_labels"] != -100
            category_true.extend(batch["category_labels"][scam_mask].cpu().tolist())
            category_pred.extend(
                category_logits.argmax(dim=1)[scam_mask].cpu().tolist()
            )
            category_probabilities.extend(
                torch.softmax(category_logits[scam_mask], dim=1).cpu().tolist()
            )
    binary_labels = ["scam" if value else "legit" for value in binary_true]
    binary_metrics_result = binary_metrics(binary_labels, np.asarray(binary_score), 0.5)
    binary_metrics_result["brier_score"] = float(
        np.mean((np.asarray(binary_score) - np.asarray(binary_true)) ** 2)
    )
    binary_metrics_result["calibration"] = (
        "Raw softmax; uncalibrated DistilBERT is comparison-only"
    )
    category_report = classification_report(
        category_true,
        category_pred,
        labels=list(range(len(categories))),
        output_dict=True,
        zero_division=0,
    )
    category_one_hot = np.column_stack(
        [np.asarray(category_true) == index for index in range(len(categories))]
    )
    category_probability_array = np.asarray(category_probabilities)
    category_metrics: dict[str, Any] = {
        "accuracy": float(
            np.mean(np.asarray(category_true) == np.asarray(category_pred))
        ),
        "precision_macro": float(
            precision_score(
                category_true,
                category_pred,
                labels=list(range(len(categories))),
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                category_true,
                category_pred,
                labels=list(range(len(categories))),
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                category_true,
                category_pred,
                labels=list(range(len(categories))),
                average="macro",
                zero_division=0,
            )
        ),
        "roc_auc_macro_ovr": float(
            roc_auc_score(category_one_hot, category_probability_array, average="macro")
        ),
        "pr_auc_macro": float(
            average_precision_score(
                category_one_hot, category_probability_array, average="macro"
            )
        ),
        "labels": categories,
        "confusion_matrix": confusion_matrix(
            category_true, category_pred, labels=list(range(len(categories)))
        ).tolist(),
        "per_class": {
            name: {
                **{
                    metric: float(category_report[str(index)][metric])
                    for metric in ("precision", "recall", "f1-score", "support")
                },
                "roc_auc": float(
                    roc_auc_score(
                        category_one_hot[:, index], category_probability_array[:, index]
                    )
                ),
                "pr_auc": float(
                    average_precision_score(
                        category_one_hot[:, index], category_probability_array[:, index]
                    )
                ),
            }
            for index, name in enumerate(categories)
        },
        "test_scam_rows": len(category_true),
    }
    path = ROOT / "results" / "metrics" / "nlp_transformer_metrics.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["test_rows"] = len(test)
    result["test_scam_rows"] = len(category_true)
    result["test_evaluation_seconds"] = time.perf_counter() - started
    result["binary_metrics"] = binary_metrics_result
    result["category_metrics"] = category_metrics
    result["test_limit"] = "full held-out split"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "test_rows": len(test),
                "test_scam_rows": len(category_true),
                "binary_metrics": binary_metrics_result,
                "category_metrics": {
                    key: category_metrics[key]
                    for key in (
                        "accuracy",
                        "precision_macro",
                        "recall_macro",
                        "f1_macro",
                    )
                },
                "metrics": str(path.relative_to(ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
