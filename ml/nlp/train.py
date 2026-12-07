"""Train, compare, calibrate, and report CPU-friendly message classifiers."""

from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report.palette import PALETTE

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "processed" / "text_messages.csv"
METRICS = ROOT / "results" / "metrics"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
ARTIFACTS = ROOT / "ml" / "nlp" / "artifacts"
SEED = 41
LABEL_ORDER = ["legit", "scam"]
CATEGORY_ORDER = [
    "account-verification",
    "delivery",
    "financial/banking",
    "impersonation",
    "investment",
    "job",
    "other",
    "phishing",
    "prize/lottery",
]


def build_vectorizer() -> FeatureUnion:
    """Create a combined word and character TF-IDF representation."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=40_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=40_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
        ]
    )


def split_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create fixed-seed stratified train, validation and test partitions."""
    train_val, test = train_test_split(
        frame, test_size=0.2, random_state=SEED, stratify=frame["binary_label"]
    )
    train, validation = train_test_split(
        train_val,
        test_size=0.1875,
        random_state=SEED,
        stratify=train_val["binary_label"],
    )
    return train, validation, test


def positive_scores(model: Any, matrix: Any) -> np.ndarray:
    """Return scam probability or an uncalibrated decision score."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(matrix)[:, list(model.classes_).index("scam")]
    scores = model.decision_function(matrix)
    return scores if list(model.classes_).index("scam") == 1 else -scores


def binary_metrics(
    y_true: list[str], scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute scalar, per-class, and thresholded binary metrics."""
    predictions = np.where(scores >= threshold, "scam", "legit")
    report = classification_report(
        y_true, predictions, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_macro": float(
            precision_score(
                y_true,
                predictions,
                labels=LABEL_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                predictions,
                labels=LABEL_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                predictions,
                labels=LABEL_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "roc_auc": float(roc_auc_score(np.asarray(y_true) == "scam", scores)),
        "pr_auc": float(average_precision_score(np.asarray(y_true) == "scam", scores)),
        "per_class": {
            label: {
                metric: float(report[label][metric])
                for metric in ("precision", "recall", "f1-score", "support")
            }
            for label in LABEL_ORDER
        },
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=LABEL_ORDER
        ).tolist(),
        "false_positive_count": int(
            sum(
                actual == "legit" and predicted == "scam"
                for actual, predicted in zip(y_true, predictions, strict=True)
            )
        ),
        "false_negative_count": int(
            sum(
                actual == "scam" and predicted == "legit"
                for actual, predicted in zip(y_true, predictions, strict=True)
            )
        ),
        "threshold": float(threshold),
    }


def save_figures(
    comparison: list[dict[str, Any]],
    y_test: list[str],
    scores: np.ndarray,
    calibrated: np.ndarray,
    confusion: list[list[int]],
    category_confusion: list[list[int]],
    category_labels: list[str],
    top_tokens: list[tuple[str, float]],
) -> None:
    """Save print-resolution comparison, confusion, ROC, reliability, and attribution figures."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = [item["model"] for item in comparison]
    values = [item["metrics"]["f1_macro"] for item in comparison]
    fig, axis = plt.subplots(figsize=(14, 6), facecolor=PALETTE["paper"])
    bars = axis.bar(
        names,
        values,
        color=[
            PALETTE["primary"] if name == names[-1] else PALETTE["ink"]
            for name in names
        ],
    )
    axis.bar_label(bars, fmt="%.3f", padding=3)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Macro F1")
    axis.set_title("NLP model comparison", loc="left", fontweight="bold")
    axis.tick_params(axis="x", rotation=30)
    axis.set_facecolor(PALETTE["paper"])
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(PALETTE["grey_200"])
    axis.grid(axis="y", color=PALETTE["grey_200"])
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "nlp_model_comparison.png", dpi=300, facecolor=PALETTE["paper"]
    )
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 8), facecolor=PALETTE["paper"])
    category_count = len(category_labels)
    for row in range(category_count):
        for col in range(category_count):
            value = category_confusion[row][col]
            y_position = category_count - row - 1
            axis.add_patch(
                plt.Rectangle(
                    (col, y_position),
                    1,
                    1,
                    facecolor=PALETTE["primary"] if row == col else PALETTE["grey_50"],
                    edgecolor=PALETTE["paper"],
                    linewidth=1,
                )
            )
            axis.text(
                col + 0.5,
                y_position + 0.5,
                f"{value:,}",
                ha="center",
                va="center",
                color=PALETTE["paper"] if row == col else PALETTE["ink"],
                fontsize=7,
            )
    axis.set_xlim(0, category_count)
    axis.set_ylim(0, category_count)
    axis.set_xticks(
        np.arange(category_count) + 0.5, category_labels, rotation=45, ha="right"
    )
    axis.set_yticks(np.arange(category_count) + 0.5, list(reversed(category_labels)))
    axis.set_title("Scam category head confusion matrix", loc="left", fontweight="bold")
    axis.set_xlabel("Predicted category")
    axis.set_ylabel("Actual category")
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "nlp_category_confusion_matrix.png",
        dpi=300,
        facecolor=PALETTE["paper"],
    )
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6, 5), facecolor=PALETTE["paper"])
    for row in range(2):
        for col in range(2):
            value = confusion[row][col]
            axis.add_patch(
                plt.Rectangle(
                    (col, 1 - row),
                    1,
                    1,
                    facecolor=PALETTE["primary"] if row == col else PALETTE["grey_50"],
                    edgecolor=PALETTE["paper"],
                    linewidth=2,
                )
            )
            axis.text(
                col + 0.5,
                1.5 - row,
                f"{value:,}",
                ha="center",
                va="center",
                color=PALETTE["paper"] if row == col else PALETTE["ink"],
                fontsize=13,
                fontweight="bold",
            )
    axis.set_xlim(0, 2)
    axis.set_ylim(0, 2)
    axis.set_xticks([0.5, 1.5], ["Legitimate", "Scam"])
    axis.set_yticks([0.5, 1.5], ["Scam", "Legitimate"])
    axis.set_title("Selected model confusion matrix", loc="left", fontweight="bold")
    axis.set_aspect("equal")
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "nlp_confusion_matrix.png", dpi=300, facecolor=PALETTE["paper"]
    )
    plt.close(fig)

    binary = np.asarray(y_test) == "scam"
    false_positive, true_positive, _ = roc_curve(binary, scores)
    fig, axis = plt.subplots(figsize=(6, 5), facecolor=PALETTE["paper"])
    axis.plot(
        false_positive,
        true_positive,
        color=PALETTE["primary"],
        linewidth=2,
        label="Selected model",
    )
    axis.plot([0, 1], [0, 1], color=PALETTE["grey_600"], linestyle="--", label="Chance")
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Receiver operating characteristic",
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color=PALETTE["grey_200"])
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "nlp_roc.png", dpi=300, facecolor=PALETTE["paper"])
    plt.close(fig)

    fraction, mean = calibration_curve_bins(binary, calibrated)
    fig, axis = plt.subplots(figsize=(6, 5), facecolor=PALETTE["paper"])
    axis.plot(
        [0, 1],
        [0, 1],
        color=PALETTE["grey_600"],
        linestyle="--",
        label="Perfect calibration",
    )
    axis.plot(
        mean,
        fraction,
        marker="o",
        color=PALETTE["primary"],
        linewidth=2,
        label="Isotonic calibrated",
    )
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted scam probability",
        ylabel="Observed scam rate",
        title="Reliability curve",
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color=PALETTE["grey_200"])
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "nlp_calibration.png", dpi=300, facecolor=PALETTE["paper"])
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 6), facecolor=PALETTE["paper"])
    tokens = top_tokens[:20][::-1]
    axis.barh(
        [word for word, _ in tokens],
        [weight for _, weight in tokens],
        color=PALETTE["primary"],
    )
    axis.set_title(
        "LIME token contributions for a scam example", loc="left", fontweight="bold"
    )
    axis.set_xlabel("Contribution toward scam class")
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(PALETTE["grey_200"])
    axis.grid(axis="x", color=PALETTE["grey_200"])
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "nlp_top_lime_tokens.png", dpi=300, facecolor=PALETTE["paper"]
    )
    plt.close(fig)


def calibration_curve_bins(
    binary: np.ndarray, probability: np.ndarray, bins: int = 10
) -> tuple[list[float], list[float]]:
    """Calculate equal-width reliability-bin means without an extra dependency."""
    limits = np.linspace(0.0, 1.0, bins + 1)
    observed: list[float] = []
    predicted: list[float] = []
    for index in range(bins):
        chosen = (probability >= limits[index]) & (
            (probability <= limits[index + 1])
            if index == bins - 1
            else (probability < limits[index + 1])
        )
        if chosen.any():
            observed.append(float(binary[chosen].mean()))
            predicted.append(float(probability[chosen].mean()))
    return observed, predicted


def main() -> None:
    """Train baseline and category models, calibrate the selected model, and save artifacts."""
    if not DATASET.is_file():
        raise FileNotFoundError(
            "Run Task 2 text preparation before training NLP models."
        )
    frame = pd.read_csv(DATASET).fillna("")
    frame["text"] = frame["text"].astype(str).str.slice(0, 4000)
    train, validation, test = split_data(frame)
    split_rows = []
    for split_name, subset in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        for index, row in subset.iterrows():
            split_rows.append(
                {
                    "row_id": int(index),
                    "split": split_name,
                    "binary_label": row["binary_label"],
                    "category": row["category"],
                    "source": row["source"],
                }
            )
    TABLES.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with (TABLES / "nlp_split_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["row_id", "split", "binary_label", "category", "source"]
        )
        writer.writeheader()
        writer.writerows(split_rows)
    vectorizer = build_vectorizer()
    x_train = vectorizer.fit_transform(train["text"])
    x_val = vectorizer.transform(validation["text"])
    x_test = vectorizer.transform(test["text"])
    y_train = train["binary_label"].tolist()
    y_val = validation["binary_label"].tolist()
    y_test = test["binary_label"].tolist()
    configurations: list[tuple[str, str, float, Any]] = []
    for c_value in (0.5, 1.0, 2.0):
        configurations.append(
            (
                "Logistic Regression",
                f"C={c_value}",
                c_value,
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=1200,
                    random_state=SEED,
                    solver="liblinear",
                ),
            )
        )
    for c_value in (0.5, 1.0, 2.0):
        configurations.append(
            (
                "Linear SVM",
                f"C={c_value}",
                c_value,
                LinearSVC(C=c_value, class_weight="balanced", random_state=SEED),
            )
        )
    configurations.append(
        (
            "Random Forest",
            "trees=160 depth=28 6k train cap",
            1.0,
            RandomForestClassifier(
                n_estimators=160,
                max_depth=28,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                max_features="sqrt",
                n_jobs=-1,
                random_state=SEED,
            ),
        )
    )
    tuning: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    for model_name, config, _, estimator in configurations:
        started = time.perf_counter()
        if model_name == "Random Forest" and x_train.shape[0] > 6000:
            rng = np.random.default_rng(SEED)
            chosen = np.concatenate(
                [
                    rng.choice(
                        np.flatnonzero(np.asarray(y_train) == label),
                        3000,
                        replace=False,
                    )
                    for label in LABEL_ORDER
                ]
            )
            estimator.fit(x_train[chosen], np.asarray(y_train)[chosen])
            note = "Stratified 6,000-row RF fit cap for CPU/memory."
        else:
            estimator.fit(x_train, y_train)
            note = ""
        validation_scores = positive_scores(estimator, x_val)
        threshold = 0.5 if hasattr(estimator, "predict_proba") else 0.0
        validation_metrics = binary_metrics(y_val, validation_scores, threshold)
        elapsed = time.perf_counter() - started
        key = f"{model_name} {config}"
        fitted[key] = (estimator, threshold, validation_metrics["f1_macro"])
        tuning.append(
            {
                "model": model_name,
                "configuration": config,
                "validation_metrics": validation_metrics,
                "fit_seconds": elapsed,
                "note": note,
            }
        )
    selected_name = max(fitted, key=lambda key: fitted[key][2])
    selected, _, _ = fitted[selected_name]
    validation_raw = positive_scores(selected, x_val)
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        validation_raw, np.asarray(y_val) == "scam"
    )
    test_raw = positive_scores(selected, x_test)
    test_calibrated = np.asarray(calibrator.predict(test_raw), dtype=float)
    comparison = []
    for name, (estimator, threshold, _) in fitted.items():
        scores = positive_scores(estimator, x_test)
        metrics = binary_metrics(
            y_test, scores, 0.5 if hasattr(estimator, "predict_proba") else 0.0
        )
        comparison.append({"model": name, "metrics": metrics})
    final_metrics = binary_metrics(y_test, test_calibrated, 0.5)
    final_metrics["brier_score"] = float(
        brier_score_loss(np.asarray(y_test) == "scam", test_calibrated)
    )
    final_metrics["uncalibrated_brier_score"] = float(
        brier_score_loss(
            np.asarray(y_test) == "scam",
            np.clip(
                test_raw
                if hasattr(selected, "predict_proba")
                else 1 / (1 + np.exp(-np.clip(test_raw, -30, 30))),
                0,
                1,
            ),
        )
    )
    final_metrics["selected_model"] = selected_name
    final_metrics["calibration"] = "Isotonic regression fitted on validation split"
    comparison_metrics = [
        {
            "model": item["model"],
            **{
                key: item["metrics"][key]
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
        for item in comparison
    ]
    transformer_metrics_path = METRICS / "nlp_transformer_metrics.json"
    transformer_result = (
        json.loads(transformer_metrics_path.read_text(encoding="utf-8"))
        if transformer_metrics_path.is_file()
        else None
    )
    if transformer_result:
        transformer_metrics = transformer_result["binary_metrics"]
        transformer_name = transformer_result["model"]
        comparison.append({"model": transformer_name, "metrics": transformer_metrics})
        comparison_metrics.append(
            {
                "model": transformer_name,
                **{
                    key: transformer_metrics[key]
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

    scam_train = train[train["binary_label"] == "scam"].copy()
    scam_test = test[test["binary_label"] == "scam"].copy()
    category_vectorizer = build_vectorizer()
    x_cat_train = category_vectorizer.fit_transform(scam_train["text"])
    x_cat_test = category_vectorizer.transform(scam_test["text"])
    category_model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1200,
        random_state=SEED,
        solver="liblinear",
    )
    category_model.fit(x_cat_train, scam_train["category"].tolist())
    category_metrics = classification_report(
        scam_test["category"],
        category_model.predict(x_cat_test),
        labels=list(category_model.classes_),
        output_dict=True,
        zero_division=0,
    )
    category_probabilities = category_model.predict_proba(x_cat_test)
    category_truth = scam_test["category"].tolist()
    category_one_hot = np.column_stack(
        [np.asarray(category_truth) == category for category in category_model.classes_]
    )
    category_metrics_out = {
        "accuracy": float(
            accuracy_score(scam_test["category"], category_model.predict(x_cat_test))
        ),
        "precision_macro": float(
            precision_score(
                scam_test["category"],
                category_model.predict(x_cat_test),
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                scam_test["category"],
                category_model.predict(x_cat_test),
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                scam_test["category"],
                category_model.predict(x_cat_test),
                average="macro",
                zero_division=0,
            )
        ),
        "roc_auc_macro_ovr": float(
            roc_auc_score(category_one_hot, category_probabilities, average="macro")
        ),
        "pr_auc_macro": float(
            average_precision_score(
                category_one_hot, category_probabilities, average="macro"
            )
        ),
        "per_class": {
            label: {
                **{
                    metric: float(category_metrics[label][metric])
                    for metric in ("precision", "recall", "f1-score", "support")
                },
                "roc_auc": float(
                    roc_auc_score(
                        category_one_hot[:, index], category_probabilities[:, index]
                    )
                ),
                "pr_auc": float(
                    average_precision_score(
                        category_one_hot[:, index], category_probabilities[:, index]
                    )
                ),
            }
            for index, label in enumerate(category_model.classes_)
        },
        "labels": list(category_model.classes_),
        "confusion_matrix": confusion_matrix(
            scam_test["category"],
            category_model.predict(x_cat_test),
            labels=list(category_model.classes_),
        ).tolist(),
        "test_scam_rows": len(scam_test),
    }

    calibration_results = {
        "brier_score": final_metrics["brier_score"],
        "uncalibrated_brier_score": final_metrics["uncalibrated_brier_score"],
        "reliability_bins": [
            {"mean_predicted": p, "observed_rate": o}
            for o, p in zip(
                *calibration_curve_bins(np.asarray(y_test) == "scam", test_calibrated),
                strict=True,
            )
        ],
    }
    fp_indices = [
        i
        for i, (truth, score) in enumerate(zip(y_test, test_calibrated, strict=True))
        if truth == "legit" and score >= 0.5
    ][:20]
    fn_indices = [
        i
        for i, (truth, score) in enumerate(zip(y_test, test_calibrated, strict=True))
        if truth == "scam" and score < 0.5
    ][:20]

    def safe_text(value: str) -> str:
        redacted = re.sub(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "<email>", value, flags=re.I
        )
        redacted = re.sub(r"(?<!\w)(?:\+?\d[\d(). -]{7,}\d)(?!\w)", "<phone>", redacted)
        return redacted[:320]

    errors = {
        "false_positives": [
            {
                "text": safe_text(str(test.iloc[i]["text"])),
                "true_label": "legit",
                "scam_probability": float(test_calibrated[i]),
            }
            for i in fp_indices
        ],
        "false_negatives": [
            {
                "text": safe_text(str(test.iloc[i]["text"])),
                "true_label": "scam",
                "scam_probability": float(test_calibrated[i]),
            }
            for i in fn_indices
        ],
    }
    try:
        from lime.lime_text import LimeTextExplainer

        def lime_predict(texts: list[str]) -> np.ndarray:
            matrix = vectorizer.transform([value[:4000] for value in texts])
            raw = positive_scores(selected, matrix)
            probability = calibrator.predict(raw)
            return np.column_stack((1 - probability, probability))

        sample_index = int(np.argmax(test_calibrated))
        lime = LimeTextExplainer(
            class_names=["legitimate", "scam"], random_state=SEED, bow=True
        )
        lime_explanation = lime.explain_instance(
            str(test.iloc[sample_index]["text"]),
            lime_predict,
            labels=(1,),
            num_features=30,
            num_samples=800,
        )
        top_tokens = [
            (str(token), float(weight))
            for token, weight in lime_explanation.as_list(label=1)
        ]
        explanation_method = "LIME (800 local perturbations)"
    except ImportError:
        top_tokens = []
        explanation_method = "LIME unavailable; linear-model feature weights retained"
    if not top_tokens and hasattr(selected, "coef_"):
        names = vectorizer.get_feature_names_out()
        weights = np.asarray(selected.coef_).ravel()
        indices = np.argsort(weights)[-30:][::-1]
        top_tokens = [(str(names[index]), float(weights[index])) for index in indices]
    confusion = final_metrics["confusion_matrix"]
    category_confusion = category_metrics_out["confusion_matrix"]
    category_labels = category_metrics_out["labels"]
    calibrated_model_name = f"{selected_name} isotonic-calibrated"
    comparison.append({"model": calibrated_model_name, "metrics": final_metrics})
    comparison_metrics.append(
        {
            "model": calibrated_model_name,
            **{
                key: final_metrics[key]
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
    save_figures(
        comparison,
        y_test,
        test_raw,
        test_calibrated,
        confusion,
        category_confusion,
        category_labels,
        top_tokens,
    )
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "binary_model": selected,
            "calibrator": calibrator,
            "category_vectorizer": category_vectorizer,
            "category_model": category_model,
            "model_name": selected_name,
            "max_chars": 4000,
        },
        ARTIFACTS / "nlp_message_detector.joblib",
        compress=3,
    )
    result = {
        "date": date.today().isoformat(),
        "seed": SEED,
        "data": {
            "rows": len(frame),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "train_label_counts": dict(Counter(train["binary_label"])),
            "validation_label_counts": dict(Counter(validation["binary_label"])),
            "test_label_counts": dict(Counter(test["binary_label"])),
            "text_max_chars": 4000,
        },
        "search": tuning,
        "comparison_test_metrics": comparison_metrics,
        "selected_model": {
            "name": selected_name,
            "threshold": 0.5,
            "calibrated_metrics": final_metrics,
            "calibration": calibration_results,
        },
        "transformer": (
            {
                "name": transformer_result["model"],
                "binary_metrics": transformer_result["binary_metrics"],
                "category_metrics": transformer_result["category_metrics"],
                "device": transformer_result["device"],
                "epochs_run": transformer_result["epochs_run"],
                "artifact": transformer_result["artifact"],
            }
            if transformer_result
            else None
        ),
        "category_head": category_metrics_out,
        "explainability": {
            "method": explanation_method,
            "top_tokens": [
                {"token": token, "weight": weight} for token, weight in top_tokens
            ],
        },
        "error_examples": errors,
        "artifacts": [
            str((ARTIFACTS / "nlp_message_detector.joblib").relative_to(ROOT))
        ],
    }
    (METRICS / "nlp_metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (TABLES / "nlp_model_comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        fields = [
            "model",
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "roc_auc",
            "pr_auc",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparison_metrics)
    print(
        json.dumps(
            {
                "selected_model": selected_name,
                "binary_metrics": final_metrics,
                "category_metrics": {
                    key: category_metrics_out[key]
                    for key in (
                        "accuracy",
                        "precision_macro",
                        "recall_macro",
                        "f1_macro",
                    )
                },
                "explainability": explanation_method,
                "results": "results/metrics/nlp_metrics.json",
                "artifact": "ml/nlp/artifacts/nlp_message_detector.joblib",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
