"""Fine-tune a small, two-head DistilBERT baseline on a CPU-sized subset."""

from __future__ import annotations

import csv
import json
import os
import random
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "HF_HOME",
    str(Path(__file__).resolve().parents[2] / "data" / "raw" / "transformers_cache"),
)

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, DistilBertModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml.nlp.train import LABEL_ORDER, ROOT, binary_metrics, split_data
from report.palette import PALETTE

DATASET = ROOT / "data" / "processed" / "text_messages.csv"
METRICS = ROOT / "results" / "metrics" / "nlp_metrics.json"
TABLE = ROOT / "results" / "tables" / "nlp_model_comparison.csv"
FIGURE = ROOT / "results" / "figures" / "nlp_model_comparison.png"
ARTIFACT = ROOT / "ml" / "nlp" / "artifacts" / "distilbert_two_head"
SEED = 41
BACKBONE = "distilbert/distilbert-base-uncased"
TRAIN_LIMIT = 1200
VAL_LIMIT = 400
TEST_LIMIT = 500
MAX_LENGTH = 96
EPOCHS = 2
BATCH_SIZE = 16


class MessageDataset(Dataset[dict[str, torch.Tensor]]):
    """Tokenized message and two target labels for the joint classifier."""

    def __init__(
        self, texts: list[str], binary: list[int], category: list[int], tokenizer: Any
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        self.binary = torch.tensor(binary, dtype=torch.long)
        self.category = torch.tensor(category, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.binary)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {key: value[index] for key, value in self.encodings.items()} | {
            "binary_labels": self.binary[index],
            "category_labels": self.category[index],
        }


class TwoHeadDistilBert(nn.Module):
    """DistilBERT encoder with binary and category classification heads."""

    def __init__(
        self, backbone: str, category_count: int, encoder_path: str | None = None
    ) -> None:
        super().__init__()
        self.encoder = DistilBertModel.from_pretrained(encoder_path or backbone)
        hidden = self.encoder.config.dim
        self.dropout = nn.Dropout(0.2)
        self.binary_head = nn.Linear(hidden, 2)
        self.category_head = nn.Linear(hidden, category_count)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(output.last_hidden_state[:, 0])
        return self.binary_head(pooled), self.category_head(pooled)


def stratified_cap(frame: pd.DataFrame, count: int) -> pd.DataFrame:
    """Keep a deterministic label-stratified subset under CPU constraints."""
    if len(frame) <= count:
        return frame
    selected, _ = train_test_split(
        frame, train_size=count, random_state=SEED, stratify=frame["binary_label"]
    )
    return selected.sort_index()


def run_epoch(
    model: TwoHeadDistilBert,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    binary_weights: torch.Tensor,
    category_weights: torch.Tensor | None,
    optimizer: Any = None,
) -> dict[str, Any]:
    """Train or evaluate one pass, masking category loss for legitimate rows."""
    training = optimizer is not None
    model.train(training)
    binary_loss_function = nn.CrossEntropyLoss(weight=binary_weights)
    category_loss_function = (
        nn.CrossEntropyLoss(weight=category_weights, ignore_index=-100)
        if category_weights is not None
        else nn.CrossEntropyLoss(ignore_index=-100)
    )
    all_binary: list[int] = []
    all_scores: list[float] = []
    all_category: list[int] = []
    all_category_pred: list[int] = []
    total_loss = 0.0
    total_rows = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, category_logits = model(batch["input_ids"], batch["attention_mask"])
            scam_mask = batch["category_labels"] != -100
            if scam_mask.any():
                category_loss = category_loss_function(
                    category_logits[scam_mask], batch["category_labels"][scam_mask]
                )
            else:
                category_loss = logits.sum() * 0.0
            loss = (
                binary_loss_function(logits, batch["binary_labels"])
                + 0.5 * category_loss
            )
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            batch_size = len(batch["binary_labels"])
            total_loss += float(loss.detach()) * batch_size
            total_rows += batch_size
            probability = torch.softmax(logits, dim=1)[:, 1]
            all_scores.extend(probability.detach().cpu().tolist())
            all_binary.extend(batch["binary_labels"].detach().cpu().tolist())
            scam_mask = batch["category_labels"] != -100
            if scam_mask.any():
                all_category.extend(
                    batch["category_labels"][scam_mask].detach().cpu().tolist()
                )
                all_category_pred.extend(
                    category_logits.argmax(dim=1)[scam_mask].detach().cpu().tolist()
                )
    return {
        "loss": total_loss / max(total_rows, 1),
        "binary": all_binary,
        "scores": all_scores,
        "category": all_category,
        "category_pred": all_category_pred,
    }


def main() -> None:
    """Fine-tune, select by validation macro F1, save artifacts, and log test metrics."""
    if not DATASET.is_file():
        raise FileNotFoundError(
            "Run Task 2 text preparation before fine-tuning DistilBERT."
        )
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = pd.read_csv(DATASET).fillna("")
    frame["text"] = frame["text"].astype(str).str.slice(0, 4000)
    train, validation, test = split_data(frame)
    train = stratified_cap(train, TRAIN_LIMIT)
    validation = stratified_cap(validation, VAL_LIMIT)
    test = stratified_cap(test, TEST_LIMIT)
    categories = sorted(
        str(value)
        for value in frame.loc[frame["binary_label"] == "scam", "category"].unique()
    )
    category_to_id = {name: index for index, name in enumerate(categories)}
    binary_to_id = {"legit": 0, "scam": 1}

    def encode(subset: pd.DataFrame) -> tuple[list[int], list[int]]:
        binary = [binary_to_id[value] for value in subset["binary_label"]]
        category = [
            category_to_id.get(value, -100) if label == "scam" else -100
            for value, label in zip(
                subset["category"], subset["binary_label"], strict=True
            )
        ]
        return binary, category

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)

    def loader(
        subset: pd.DataFrame, shuffle: bool
    ) -> DataLoader[dict[str, torch.Tensor]]:
        binary, category = encode(subset)
        dataset = MessageDataset(subset["text"].tolist(), binary, category, tokenizer)
        return DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0
        )

    train_loader = loader(train, True)
    val_loader = loader(validation, False)
    test_loader = loader(test, False)
    binary_counts = np.bincount(
        [binary_to_id[value] for value in train["binary_label"]], minlength=2
    )
    binary_weight = torch.tensor(
        len(train) / (2.0 * binary_counts), dtype=torch.float32, device=device
    )
    scam_category_counts = Counter(
        str(value) for value in train.loc[train["binary_label"] == "scam", "category"]
    )
    category_weight = torch.tensor(
        [
            len(train[train["binary_label"] == "scam"])
            / max(len(categories) * scam_category_counts.get(name, 0), 1)
            for name in categories
        ],
        dtype=torch.float32,
        device=device,
    )
    model = TwoHeadDistilBert(BACKBONE, len(categories)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    best_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    patience = 1
    stale_epochs = 0
    started = time.perf_counter()
    for epoch in range(EPOCHS):
        train_result = run_epoch(
            model, train_loader, device, binary_weight, category_weight, optimizer
        )
        validation_result = run_epoch(
            model, val_loader, device, binary_weight, category_weight
        )
        val_labels = [
            "scam" if value == 1 else "legit" for value in validation_result["binary"]
        ]
        val_probabilities = np.asarray(validation_result["scores"])
        val_f1 = float(
            f1_score(
                val_labels,
                np.where(val_probabilities >= 0.5, "scam", "legit"),
                labels=LABEL_ORDER,
                average="macro",
                zero_division=0,
            )
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_result["loss"],
                "validation_loss": validation_result["loss"],
                "validation_f1_macro": val_f1,
            }
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            stale_epochs = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    test_result = run_epoch(model, test_loader, device, binary_weight, category_weight)
    test_labels = ["scam" if value == 1 else "legit" for value in test_result["binary"]]
    test_scores = np.asarray(test_result["scores"])
    metrics = binary_metrics(test_labels, test_scores, 0.5)
    category_true = np.asarray(test_result["category"])
    category_pred = np.asarray(test_result["category_pred"])
    category_report = classification_report(
        category_true,
        category_pred,
        labels=list(range(len(categories))),
        output_dict=True,
        zero_division=0,
    )
    category_metrics = {
        "accuracy": float(np.mean(category_true == category_pred)),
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
        "per_class": {
            name: {
                metric: float(category_report[str(index)][metric])
                for metric in ("precision", "recall", "f1-score", "support")
            }
            for index, name in enumerate(categories)
        },
        "confusion_matrix": confusion_matrix(
            category_true, category_pred, labels=list(range(len(categories)))
        ).tolist(),
        "labels": categories,
    }
    metrics["brier_score"] = float(
        brier_score_loss(np.asarray(test_labels) == "scam", test_scores)
    )
    metrics["calibration"] = (
        "Raw softmax probabilities; baseline calibrated model remains the packaged inference default"
    )
    metrics["selected_model"] = "DistilBERT two-head CPU fine-tune"
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(ARTIFACT / "encoder")
    tokenizer.save_pretrained(ARTIFACT / "tokenizer")
    head_state = {
        key: value
        for key, value in best_state.items()
        if key.startswith(("binary_head.", "category_head."))
    }
    torch.save(
        {
            "head_state": head_state,
            "category_labels": categories,
            "binary_labels": ["legit", "scam"],
        },
        ARTIFACT / "heads.pt",
    )
    elapsed = time.perf_counter() - started
    result = {
        "date": date.today().isoformat(),
        "model": "DistilBERT two-head fine-tune",
        "backbone": BACKBONE,
        "device": str(device),
        "seed": SEED,
        "epochs_requested": EPOCHS,
        "epochs_run": len(history),
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "train_limit": TRAIN_LIMIT,
        "validation_limit": VAL_LIMIT,
        "test_limit": TEST_LIMIT,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "category_labels": categories,
        "epoch_history": history,
        "training_seconds": elapsed,
        "binary_metrics": metrics,
        "category_metrics": category_metrics,
        "limitations": "CPU subset; uncased English backbone; one source-mixed random split; rule-generated category labels; not calibrated; not robustly multilingual.",
        "artifact": str(ARTIFACT.relative_to(ROOT)),
    }
    metrics_path = ROOT / "results" / "metrics" / "nlp_transformer_metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if METRICS.is_file():
        baseline = json.loads(METRICS.read_text(encoding="utf-8"))
        baseline["transformer"] = {
            "name": result["model"],
            "binary_metrics": metrics,
            "category_metrics": category_metrics,
            "device": str(device),
            "epochs_run": len(history),
            "artifact": result["artifact"],
        }
        METRICS.write_text(
            json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    try:
        with TABLE.open("r", encoding="utf-8", newline="") as stream:
            table_rows = list(csv.DictReader(stream))
    except FileNotFoundError:
        table_rows = []
    table_rows = [row for row in table_rows if row["model"] != result["model"]]
    table_rows.append(
        {
            "model": result["model"],
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
        }
    )
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "model",
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "roc_auc",
                "pr_auc",
            ],
        )
        writer.writeheader()
        writer.writerows(table_rows)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(10, 5), facecolor=PALETTE["paper"])
    bars = axis.bar(
        [row["model"] for row in table_rows],
        [float(row["f1_macro"]) for row in table_rows],
        color=[
            PALETTE["primary"] if row["model"] == result["model"] else PALETTE["ink"]
            for row in table_rows
        ],
    )
    axis.bar_label(bars, fmt="%.3f", padding=3)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Macro F1")
    axis.set_title("NLP model comparison", loc="left", fontweight="bold")
    axis.tick_params(axis="x", rotation=20)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(PALETTE["grey_200"])
    axis.grid(axis="y", color=PALETTE["grey_200"])
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=300, facecolor=PALETTE["paper"])
    plt.close(fig)
    print(
        json.dumps(
            {
                "device": str(device),
                "epochs_run": len(history),
                "training_seconds": elapsed,
                "binary_metrics": metrics,
                "category_metrics": {
                    key: category_metrics[key]
                    for key in (
                        "accuracy",
                        "precision_macro",
                        "recall_macro",
                        "f1_macro",
                    )
                },
                "artifact": str(ARTIFACT.relative_to(ROOT)),
                "metrics": str(metrics_path.relative_to(ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
