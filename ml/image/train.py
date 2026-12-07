"""CPU-aware training and rigorous held-generator image evaluation."""

from __future__ import annotations

import base64
import io
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from ml.image.models import build_encoder, build_head, encode_features
from ml.image.pipeline import INPUT_SIZE, decode_image, image_tensor, spectrum_image
from report.palette import PALETTE

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "results/tables/image_manifest.csv"
ARTIFACT_DIR = ROOT / "ml/image/artifacts"
METRICS_DIR = ROOT / "results/metrics"
TABLE_DIR = ROOT / "results/tables"
FIGURE_DIR = ROOT / "results/figures"
SEED = 41
EPOCHS = 8
BATCH_SIZE = 24
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAMES = ("resnet18", "resnet18_fft", "efficientnet_b0", "vit_tiny")


@dataclass
class Sample:
    """Image plus curated binary label and available generator metadata."""

    image: Image.Image
    label: int
    generator: str
    image_id: str
    path: str


def _seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))


def _decode_records(frame: pd.DataFrame) -> list[Sample]:
    samples: list[Sample] = []
    for row in frame.itertuples(index=False):
        path = ROOT / row.path
        decoded, warnings_list = decode_image(path.read_bytes())
        if decoded is None:
            raise ValueError(
                f"Manifest image failed validation: {row.path}: {warnings_list}"
            )
        samples.append(
            Sample(
                decoded.image,
                int(row.label == "ai"),
                str(row.generator),
                Path(row.path).stem,
                str(row.path),
            )
        )
    return samples


def split_manifest(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic train/validation/in-distribution/cross-generator splits."""
    train_source = frame[(frame.split == "train") & (frame.label == "ai")]
    train_rows: list[pd.DataFrame] = []
    val_rows: list[pd.DataFrame] = []
    id_test_rows: list[pd.DataFrame] = []
    for generator in ("ADM", "BigGAN", "GLIDE"):
        rows = (
            train_source[train_source.generator == generator]
            .sample(frac=1, random_state=SEED + len(train_rows))
            .reset_index(drop=True)
        )
        if len(rows) < 400:
            raise ValueError(
                f"Expected 400 examples for train generator {generator}, found {len(rows)}"
            )
        train_rows.append(rows.iloc[:200])
        val_rows.append(rows.iloc[200:250])
        id_test_rows.append(rows.iloc[250:400])
    real_rows = (
        frame[(frame.split == "train") & (frame.label == "real")]
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )
    if len(real_rows) < 1200:
        raise ValueError("Expected the prepared 1,200-image real training pool.")
    real_train, real_val, real_test = (
        real_rows.iloc[:600],
        real_rows.iloc[600:750],
        real_rows.iloc[750:1200],
    )
    train = (
        pd.concat([*train_rows, real_train], ignore_index=True)
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )
    validation = (
        pd.concat([*val_rows, real_val], ignore_index=True)
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )
    in_distribution = (
        pd.concat([*id_test_rows, real_test], ignore_index=True)
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )
    cross_ai = frame[
        (frame.split == "test")
        & (frame.label == "ai")
        & (frame.generator == "Midjourney")
    ]
    cross_real = frame[(frame.split == "test") & (frame.label == "real")]
    cross_generator = (
        pd.concat([cross_ai, cross_real], ignore_index=True)
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )
    if set(train.path) & (
        set(validation.path) | set(in_distribution.path) | set(cross_generator.path)
    ):
        raise RuntimeError("Image rows overlap between train and evaluation partitions")
    return train, validation, in_distribution, cross_generator


def _view_tensor(
    sample: Sample, name: str, augment: bool, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = (0.5, 0.5, 0.5) if name == "vit_tiny" else (0.485, 0.456, 0.406)
    std = (0.5, 0.5, 0.5) if name == "vit_tiny" else (0.229, 0.224, 0.225)
    return image_tensor(
        sample.image, INPUT_SIZE, augment=augment, seed=seed, mean=mean, std=std
    )


def _extract(
    encoder: nn.Module,
    name: str,
    samples: Iterable[Sample],
    views: list[tuple[bool, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
    samples_list = list(samples)
    if views is None:
        views = [(False, 0)] * len(samples_list)
    if len(views) != len(samples_list):
        raise ValueError("Every sample needs one preprocessing view")
    feature_batches: list[np.ndarray] = []
    spectrum_batches: list[np.ndarray] = []
    labels: list[int] = []
    generators: list[str] = []
    image_ids: list[str] = []
    for start in range(0, len(samples_list), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(samples_list))
        tensor_views = [
            _view_tensor(samples_list[i], name, views[i][0], views[i][1])
            for i in range(start, stop)
        ]
        images = torch.stack([pair[0] for pair in tensor_views]).to(DEVICE)
        spectrum = torch.stack([pair[1] for pair in tensor_views]).to(DEVICE)
        features = encode_features(encoder, name, images)
        feature_batches.append(features.cpu().numpy().astype(np.float32))
        spectrum_batches.append(spectrum.cpu().numpy().astype(np.float32))
        labels.extend(sample.label for sample in samples_list[start:stop])
        generators.extend(sample.generator for sample in samples_list[start:stop])
        image_ids.extend(sample.image_id for sample in samples_list[start:stop])
        if start == 0 or (start // BATCH_SIZE) % 25 == 0:
            print(f"Feature extraction {name}: {stop}/{len(samples_list)}", flush=True)
    return (
        np.concatenate(feature_batches),
        np.asarray(labels, dtype=np.int64),
        generators,
        image_ids,
        np.concatenate(spectrum_batches),
    )


def _head_train(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    model_name: str,
) -> tuple[nn.Module, np.ndarray, list[dict[str, float]]]:
    _seed_everything(SEED)
    head = build_head(x_train.shape[1]).to(DEVICE)
    features = torch.from_numpy(x_train).to(DEVICE)
    targets = torch.from_numpy(y_train).to(DEVICE)
    val_features = torch.from_numpy(x_val).to(DEVICE)
    val_targets = torch.from_numpy(y_val).to(DEVICE)
    optimizer = AdamW(head.parameters(), lr=2e-3, weight_decay=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience = 2
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(EPOCHS):
        head.train()
        order = torch.randperm(len(features), device=DEVICE)
        total_loss = 0.0
        for start in range(0, len(order), 64):
            indices = order[start : start + 64]
            optimizer.zero_grad(set_to_none=True)
            logits = head(features[indices])
            loss = criterion(logits, targets[indices])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(indices)
        scheduler.step()
        head.eval()
        with torch.no_grad():
            val_logits = head(val_features)
            val_loss = float(criterion(val_logits, val_targets).item())
            val_pred = val_logits.argmax(dim=1).cpu().numpy()
            val_accuracy = float(accuracy_score(y_val, val_pred))
        history.append(
            {
                "model": model_name,
                "epoch": float(epoch + 1),
                "train_loss": total_loss / len(features),
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in head.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError("Image head training produced no checkpoint")
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        logits = head(val_features).cpu().numpy()
    return head, logits, history


def _temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature on validation logits by minimizing NLL."""

    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        scaled = logits / temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        log_probs = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        return float(-log_probs[np.arange(len(labels)), labels].mean())

    result = minimize_scalar(
        objective, bounds=(np.log(0.05), np.log(20)), method="bounded"
    )
    return float(np.exp(result.x))


def _probabilities(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def _thresholds(y_val: np.ndarray, ai_prob: np.ndarray) -> dict[str, float]:
    grid = np.linspace(0.05, 0.95, 181)
    ai_candidates: list[tuple[float, float, float]] = []
    real_candidates: list[tuple[float, float, float]] = []
    for cut in grid:
        ai_pred = (ai_prob >= cut).astype(int)
        ai_precision = precision_score(y_val, ai_pred, zero_division=0)
        ai_recall = recall_score(y_val, ai_pred, zero_division=0)
        ai_f1 = f1_score(y_val, ai_pred, zero_division=0)
        if ai_precision >= 0.90:
            ai_candidates.append((ai_recall, cut, ai_f1))
        real_pred = (ai_prob <= cut).astype(int)
        real_precision = precision_score(1 - y_val, real_pred, zero_division=0)
        real_recall = recall_score(1 - y_val, real_pred, zero_division=0)
        real_f1 = f1_score(1 - y_val, real_pred, zero_division=0)
        if real_precision >= 0.90:
            real_candidates.append((real_recall, cut, real_f1))
    ai_cut = (
        min(ai_candidates, key=lambda item: (-item[0], -item[2]))[1]
        if ai_candidates
        else 0.5
    )
    real_cut = (
        max(real_candidates, key=lambda item: (item[1], item[0]))[1]
        if real_candidates
        else 0.5
    )
    if real_cut >= ai_cut:
        midpoint = (real_cut + ai_cut) / 2
        real_cut, ai_cut = max(0.05, midpoint - 0.05), min(0.95, midpoint + 0.05)
    return {
        "likely_real_max_ai_probability": float(real_cut),
        "likely_ai_min_ai_probability": float(ai_cut),
        "selection_rule": "validation precision target >= 0.90, maximize recall; preserve uncertainty band",
    }


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    confidence = np.maximum(p[:, 0], p[:, 1])
    prediction = p.argmax(axis=1)
    correct = (prediction == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence >= low) & (
            confidence < high if high < 1 else confidence <= high
        )
        if mask.any():
            error += float(
                mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
            )
    return error


def _metric_block(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    prediction = (p[:, 1] >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p[:, 1])),
        "pr_auc": float(average_precision_score(y, p[:, 1])),
        "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
        "per_class": classification_report(
            y,
            prediction,
            labels=[0, 1],
            target_names=["real", "ai"],
            output_dict=True,
            zero_division=0,
        ),
        "ece": _ece(y, p),
    }


def _read_model_logits(head: nn.Module, x: np.ndarray) -> np.ndarray:
    head.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            batch = torch.from_numpy(x[start : start + 256]).to(DEVICE)
            parts.append(head(batch).cpu().numpy())
    return np.concatenate(parts)


def _transform_image(image: Image.Image, operation: str) -> Image.Image:
    if operation.startswith("jpeg_q"):
        quality = int(operation.split("q")[-1])
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")
    if operation.startswith("resize_"):
        fraction = float(operation.split("_")[1]) / 100
        small = (
            max(1, int(image.width * fraction)),
            max(1, int(image.height * fraction)),
        )
        return image.resize(small, Image.Resampling.BILINEAR)
    if operation == "gaussian_blur":
        return image.filter(ImageFilter.GaussianBlur(radius=1.5))
    if operation == "screenshot_recompression":
        resized = image.resize(
            (max(1, int(image.width * 0.9)), max(1, int(image.height * 0.9))),
            Image.Resampling.BILINEAR,
        )
        buffer = io.BytesIO()
        resized.save(buffer, "JPEG", quality=55)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")
    return image.copy()


def _write_figures(
    comparison: pd.DataFrame,
    val_y: np.ndarray,
    val_p: np.ndarray,
    id_y: np.ndarray,
    id_p: np.ndarray,
    cross_y: np.ndarray,
    cross_p: np.ndarray,
    robustness: pd.DataFrame,
    histories: list[dict[str, float]],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": PALETTE["grey_200"],
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["grey_600"],
            "ytick.color": PALETTE["grey_600"],
        }
    )
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=PALETTE["paper"])
    x = np.arange(len(comparison))
    width = 0.36
    ax.bar(
        x - width / 2,
        comparison.in_distribution_f1,
        width,
        color=PALETTE["primary"],
        label="In-distribution F1",
    )
    ax.bar(
        x + width / 2,
        comparison.cross_generator_f1,
        width,
        color=PALETTE["ink"],
        label="Held-generator F1",
    )
    ax.set_xticks(x, comparison.model, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 score")
    ax.set_title("Image detector candidate comparison")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "image_model_comparison.png", dpi=300, facecolor=PALETTE["paper"]
    )
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=PALETTE["paper"])
    RocCurveDisplay.from_predictions(
        id_y, id_p[:, 1], ax=ax, color=PALETTE["primary"], name="In-distribution"
    )
    RocCurveDisplay.from_predictions(
        cross_y, cross_p[:, 1], ax=ax, color=PALETTE["ink"], name="Held generator"
    )
    ax.plot([0, 1], [0, 1], color=PALETTE["grey_600"], linestyle="--")
    ax.set_title("Image authenticity ROC curves")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "image_roc.png", dpi=300, facecolor=PALETTE["paper"])
    plt.close(fig)
    edges = np.linspace(0, 1, 11)
    confidence = np.max(val_p, axis=1)
    correctness = (val_p.argmax(axis=1) == val_y).astype(float)
    bin_confidence, bin_accuracy = [], []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence >= low) & (
            confidence < high if high < 1 else confidence <= high
        )
        if mask.any():
            bin_confidence.append(float(confidence[mask].mean()))
            bin_accuracy.append(float(correctness[mask].mean()))
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=PALETTE["paper"])
    ax.plot(
        bin_confidence,
        bin_accuracy,
        marker="o",
        color=PALETTE["primary"],
        label="Validation",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["ink"], label="Ideal")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean confidence",
        ylabel="Observed accuracy",
        title="Temperature-scaled reliability diagram",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "image_calibration.png", dpi=300, facecolor=PALETTE["paper"]
    )
    plt.close(fig)
    for name, y, p, filename in (
        ("In-distribution", id_y, id_p, "image_confusion_in_distribution.png"),
        ("Held generator", cross_y, cross_p, "image_confusion_cross_generator.png"),
    ):
        fig, ax = plt.subplots(figsize=(5, 5), facecolor=PALETTE["paper"])
        cmap = __import__(
            "matplotlib.colors", fromlist=["ListedColormap"]
        ).ListedColormap([PALETTE["grey_50"], PALETTE["primary"]])
        ConfusionMatrixDisplay.from_predictions(
            y,
            p[:, 1] >= 0.5,
            labels=[0, 1],
            display_labels=["Real", "AI"],
            cmap=cmap,
            colorbar=False,
            ax=ax,
        )
        ax.set_title(f"{name} confusion matrix")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / filename, dpi=300, facecolor=PALETTE["paper"])
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=PALETTE["paper"])
    for subset, color in (
        ("in_distribution", PALETTE["primary"]),
        ("cross_generator", PALETTE["ink"]),
    ):
        rows = robustness[robustness.subset == subset]
        ax.plot(
            rows.operation,
            rows.f1,
            marker="o",
            color=color,
            label=subset.replace("_", " "),
        )
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 score")
    ax.set_title("Robustness degradation by image transformation")
    ax.tick_params(axis="x", rotation=24)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "image_robustness.png", dpi=300, facecolor=PALETTE["paper"]
    )
    plt.close(fig)
    history = pd.DataFrame(histories)
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=PALETTE["paper"])
    selected = history[
        history.model == comparison.iloc[comparison.validation_pr_auc.argmax()].model
    ]
    ax.plot(
        selected.epoch,
        selected.train_loss,
        marker="o",
        color=PALETTE["primary"],
        label="Train loss",
    )
    ax.plot(
        selected.epoch,
        selected.validation_loss,
        marker="o",
        color=PALETTE["ink"],
        label="Validation loss",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Selected image model training curve")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "image_training_curves.png", dpi=300, facecolor=PALETTE["paper"]
    )
    plt.close(fig)


def main() -> None:
    _seed_everything()
    for path in (ARTIFACT_DIR, METRICS_DIR, TABLE_DIR, FIGURE_DIR):
        path.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    required = {"path", "label", "generator", "split", "source_sha256"}
    if missing := required - set(manifest.columns):
        raise ValueError(f"Image manifest is missing columns: {sorted(missing)}")
    if manifest.source_sha256.duplicated().any():
        raise ValueError("Exact image duplicates are present in the manifest")
    train_df, val_df, id_df, cross_df = split_manifest(manifest)
    train_samples, val_samples, id_samples, cross_samples = map(
        _decode_records, (train_df, val_df, id_df, cross_df)
    )
    if len(
        {sample.path for sample in train_samples}
        & {sample.path for sample in val_samples + id_samples + cross_samples}
    ):
        raise RuntimeError("Image path leakage between training and evaluation")
    train_views: list[tuple[bool, int]] = []
    augmented_samples: list[Sample] = []
    for index, sample in enumerate(train_samples):
        augmented_samples.extend((sample, sample))
        train_views.extend(((False, SEED + index), (True, SEED + 10000 + index)))
    comparison_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, float]] = []
    model_store: dict[str, dict[str, Any]] = {}
    feature_cache: dict[
        str, dict[str, tuple[np.ndarray, np.ndarray, list[str], list[str], np.ndarray]]
    ] = {}
    for name in MODEL_NAMES:
        started = time.perf_counter()
        encoder, _ = build_encoder(name, pretrained=True)
        encoder.to(DEVICE)
        base_name = name.removesuffix("_fft")
        if base_name not in feature_cache:
            feature_cache[base_name] = {
                "train": _extract(encoder, base_name, augmented_samples, train_views),
                "validation": _extract(encoder, base_name, val_samples),
                "in_distribution": _extract(encoder, base_name, id_samples),
                "cross_generator": _extract(encoder, base_name, cross_samples),
            }
        cached = feature_cache[base_name]
        x_train, y_train, _, _, train_spectrum = cached["train"]
        x_val, y_val, _, _, val_spectrum = cached["validation"]
        x_id, y_id, id_generators, id_names, id_spectrum = cached["in_distribution"]
        x_cross, y_cross, cross_generators, cross_names, cross_spectrum = cached[
            "cross_generator"
        ]
        if name.endswith("_fft"):
            x_train = np.concatenate((x_train, train_spectrum), axis=1)
            x_val = np.concatenate((x_val, val_spectrum), axis=1)
            x_id = np.concatenate((x_id, id_spectrum), axis=1)
            x_cross = np.concatenate((x_cross, cross_spectrum), axis=1)
        head, val_logits, history = _head_train(x_train, y_train, x_val, y_val, name)
        temperature = _temperature(val_logits, y_val)
        val_probability = _probabilities(val_logits, temperature)
        thresholds = _thresholds(y_val, val_probability[:, 1])
        id_probability = _probabilities(_read_model_logits(head, x_id), temperature)
        cross_probability = _probabilities(
            _read_model_logits(head, x_cross), temperature
        )
        id_metrics = _metric_block(y_id, id_probability)
        cross_metrics = _metric_block(y_cross, cross_probability)
        validation_metrics = _metric_block(y_val, val_probability)
        comparison_rows.append(
            {
                "model": name,
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_f1": validation_metrics["f1"],
                "validation_pr_auc": validation_metrics["pr_auc"],
                "in_distribution_accuracy": id_metrics["accuracy"],
                "in_distribution_precision": id_metrics["precision"],
                "in_distribution_recall": id_metrics["recall"],
                "in_distribution_f1": id_metrics["f1"],
                "in_distribution_roc_auc": id_metrics["roc_auc"],
                "in_distribution_pr_auc": id_metrics["pr_auc"],
                "cross_generator_accuracy": cross_metrics["accuracy"],
                "cross_generator_precision": cross_metrics["precision"],
                "cross_generator_recall": cross_metrics["recall"],
                "cross_generator_f1": cross_metrics["f1"],
                "cross_generator_roc_auc": cross_metrics["roc_auc"],
                "cross_generator_pr_auc": cross_metrics["pr_auc"],
                "cross_generator_f1_gap": cross_metrics["f1"] - id_metrics["f1"],
                "temperature": temperature,
                "validation_ece": validation_metrics["ece"],
                "in_distribution_ece": id_metrics["ece"],
                "cross_generator_ece": cross_metrics["ece"],
                "candidate_pipeline_seconds": time.perf_counter() - started,
            }
        )
        history_rows.extend(history)
        model_store[name] = {
            "encoder": encoder,
            "head": head,
            "temperature": temperature,
            "thresholds": thresholds,
            "config": encoder.config.to_dict() if name == "vit_tiny" else None,
            "id": (x_id, y_id, id_probability, id_generators, id_names),
            "cross": (
                x_cross,
                y_cross,
                cross_probability,
                cross_generators,
                cross_names,
            ),
            "validation": (y_val, val_probability),
        }
        print(
            f"{name}: ID F1={id_metrics['f1']:.4f}, held-generator F1={cross_metrics['f1']:.4f}, validation PR-AUC={validation_metrics['pr_auc']:.4f}",
            flush=True,
        )
    comparison = pd.DataFrame(comparison_rows)
    # Candidate selection uses validation PR-AUC only, never either test set.
    selected_name = str(comparison.loc[comparison.validation_pr_auc.idxmax(), "model"])
    selected = model_store[selected_name]
    encoder, head = selected["encoder"], selected["head"]
    _, id_y, id_p, id_generators, _ = selected["id"]
    _, cross_y, cross_p, cross_generators, _ = selected["cross"]
    val_y, val_p = selected["validation"]
    id_items = id_samples
    cross_items = cross_samples
    operations = (
        "original",
        "jpeg_q95",
        "jpeg_q75",
        "jpeg_q50",
        "resize_50",
        "resize_25",
        "gaussian_blur",
        "screenshot_recompression",
    )
    robustness_rows: list[dict[str, Any]] = []
    for subset_name, subset in (
        ("in_distribution", id_items),
        ("cross_generator", cross_items),
    ):
        for operation in operations:
            variant = (
                subset
                if operation == "original"
                else [
                    Sample(
                        _transform_image(item.image, operation),
                        item.label,
                        item.generator,
                        item.image_id,
                        item.path,
                    )
                    for item in subset
                ]
            )
            feats, labels, _, _, spectra = _extract(encoder, selected_name, variant)
            if selected_name.endswith("_fft"):
                feats = np.concatenate((feats, spectra), axis=1)
            probabilities = _probabilities(
                _read_model_logits(head, feats), selected["temperature"]
            )
            measures = _metric_block(labels, probabilities)
            robustness_rows.append(
                {
                    "subset": subset_name,
                    "operation": operation,
                    **{
                        key: measures[key]
                        for key in (
                            "accuracy",
                            "precision",
                            "recall",
                            "f1",
                            "roc_auc",
                            "pr_auc",
                            "ece",
                        )
                    },
                    "rows": len(labels),
                }
            )
            print(
                f"Robustness {subset_name} {operation}: F1={measures['f1']:.4f}",
                flush=True,
            )
    robustness = pd.DataFrame(robustness_rows)
    pd.DataFrame(history_rows).to_csv(
        TABLE_DIR / "image_training_history.csv", index=False
    )
    comparison.to_csv(TABLE_DIR / "image_model_comparison.csv", index=False)
    robustness.to_csv(TABLE_DIR / "image_robustness.csv", index=False)
    per_generator: list[dict[str, Any]] = []
    for generator in ("ADM", "BigGAN", "GLIDE", "Midjourney"):
        if generator == "Midjourney":
            source_items = cross_items
            prediction_probs = cross_p
            selected_mask = np.asarray(
                [g == "Midjourney" or g == "real" for g in cross_generators]
            )
        else:
            source_items = id_items
            prediction_probs = id_p
            selected_mask = np.asarray(
                [g == generator or g == "real" for g in id_generators]
            )
        truth = np.asarray(
            [item.label for item, take in zip(source_items, selected_mask) if take]
        )
        probs = prediction_probs[selected_mask]
        per_generator.append(
            {
                "generator": generator,
                "comparison_control": "real images from matching evaluation partition",
                "rows": int(selected_mask.sum()),
                "ai_rows": int(truth.sum()),
                "real_rows": int((truth == 0).sum()),
                **_metric_block(truth, probs),
            }
        )
    pd.DataFrame(
        [
            {
                key: value
                for key, value in row.items()
                if key != "per_class" and key != "confusion_matrix"
            }
            for row in per_generator
        ]
    ).to_csv(TABLE_DIR / "image_per_generator.csv", index=False)
    val_metrics = _metric_block(val_y, val_p)
    id_metrics = _metric_block(id_y, id_p)
    cross_metrics = _metric_block(cross_y, cross_p)
    metrics = {
        "selected_model": selected_name,
        "selection_metric": "validation PR-AUC",
        "seed": SEED,
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "mixed_precision": False,
        "epochs_max": EPOCHS,
        "batch_size": BATCH_SIZE,
        "train_rows": len(train_samples),
        "train_views": len(augmented_samples),
        "validation_rows": len(val_samples),
        "in_distribution_rows": len(id_samples),
        "cross_generator_rows": len(cross_samples),
        "train_generators": ["ADM", "BigGAN", "GLIDE"],
        "held_out_generator": "Midjourney",
        "subject_breakdown_available": False,
        "subject_breakdown_note": "Task 2 manifest has no subject labels; all-subject benchmark, not face-only.",
        "validation": val_metrics,
        "in_distribution": id_metrics,
        "cross_generator": cross_metrics,
        "cross_generator_f1_gap_vs_in_distribution": float(
            cross_metrics["f1"] - id_metrics["f1"]
        ),
        "thresholds": selected["thresholds"],
        "models": {row["model"]: row for row in comparison_rows},
        "per_generator": per_generator,
        "robustness": robustness_rows,
    }
    (METRICS_DIR / "image_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    encoder_config = selected["config"]
    torch.save(
        {
            "model_name": selected_name,
            "encoder_state_dict": encoder.state_dict(),
            "head_state_dict": head.state_dict(),
            "encoder_config": encoder_config,
            "temperature": selected["temperature"],
            "thresholds": selected["thresholds"],
            "input_size": INPUT_SIZE,
            "fft_branch": selected_name.endswith("_fft"),
            "validation_ece": val_metrics["ece"],
            "seed": SEED,
        },
        ARTIFACT_DIR / "image_detector.pt",
    )
    # Selected-model Grad-CAM/attention heatmap examples and spectrum visual.
    from ml.image.predictor import ImagePredictor

    predictor = ImagePredictor(ARTIFACT_DIR / "image_detector.pt")
    example_indices: list[int] = []
    for wanted in (
        ("real", "real"),
        ("ai", "ADM"),
        ("ai", "BigGAN"),
        ("ai", "GLIDE"),
        ("real", "real"),
        ("ai", "Midjourney"),
        ("ai", "Midjourney"),
        ("real", "real"),
    ):
        pool = (
            cross_items
            if wanted[1] == "Midjourney"
            or (wanted[0] == "real" and len(example_indices) >= 4)
            else id_items
        )
        index = next(
            (
                i
                for i, item in enumerate(pool)
                if item.label == int(wanted[0] == "ai")
                and (wanted[1] == "real" or item.generator == wanted[1])
                and i not in example_indices
            ),
            None,
        )
        if index is not None:
            example_indices.append(index)
            item = pool[index]
            payload = (ROOT / item.path).read_bytes()
            result = predictor.predict(payload)
            overlay = Image.open(
                io.BytesIO(base64.b64decode(result["heatmap_png_base64"]))
            ).convert("RGB")
            overlay.save(
                FIGURE_DIR / f"image_gradcam_example_{len(example_indices):02d}.png",
                dpi=(300, 300),
            )
    spectrum_source = next(item for item in id_items if item.label == 1)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), facecolor=PALETTE["paper"])
    axes[0].imshow(spectrum_source.image)
    axes[0].set_title("Input image")
    axes[1].imshow(spectrum_image(spectrum_source.image), cmap="gray")
    axes[1].set_title("Log FFT magnitude")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "image_frequency_spectrum.png", dpi=300, facecolor=PALETTE["paper"]
    )
    plt.close(fig)
    _write_figures(
        comparison, val_y, val_p, id_y, id_p, cross_y, cross_p, robustness, history_rows
    )
    timings = []
    sample_bytes = (ROOT / id_samples[0].path).read_bytes()
    predictor.predict(sample_bytes)
    for _ in range(10):
        start = time.perf_counter()
        predictor.predict(sample_bytes)
        timings.append((time.perf_counter() - start) * 1000)
    (METRICS_DIR / "image_latency.json").write_text(
        json.dumps(
            {
                "device": str(DEVICE),
                "samples": len(timings),
                "mean_ms": float(np.mean(timings)),
                "median_ms": float(np.median(timings)),
                "p95_ms": float(np.percentile(timings, 95)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_model": selected_name,
                "validation_pr_auc": float(
                    comparison.loc[
                        comparison.model == selected_name, "validation_pr_auc"
                    ].iloc[0]
                ),
                "in_distribution": {
                    k: id_metrics[k]
                    for k in (
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "roc_auc",
                        "pr_auc",
                        "ece",
                    )
                },
                "cross_generator": {
                    k: cross_metrics[k]
                    for k in (
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "roc_auc",
                        "pr_auc",
                        "ece",
                    )
                },
                "thresholds": selected["thresholds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
