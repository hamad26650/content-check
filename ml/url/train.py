"""Train, compare, calibrate, and evaluate offline URL phishing models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.url.features import FEATURE_NAMES, URLFeatureExtractor
from report.palette import PALETTE

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/urls.csv"
ARTIFACTS = ROOT / "ml/url/artifacts"
METRICS = ROOT / "results/metrics"
TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"
SEED = 41
MAX_TRAIN_ROWS = 60000


def _candidate_models(y_train: np.ndarray) -> dict[str, Any]:
    positive = max(1, int(y_train.sum()))
    negative = max(1, len(y_train) - positive)
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=400, random_state=SEED
            ),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.9,
            reg_lambda=1.5,
            scale_pos_weight=negative / positive,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=6,
            random_state=SEED,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=140,
            num_leaves=31,
            learning_rate=0.08,
            class_weight="balanced",
            verbosity=-1,
            n_jobs=6,
            random_state=SEED,
        ),
    }


def _probability(model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    score = np.asarray(model.decision_function(X))
    return 1.0 / (1.0 + np.exp(-np.clip(score, -35, 35)))


def _metrics(
    y_true: np.ndarray, probability: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    pred = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def _save_figures(
    rows: list[dict[str, Any]],
    y_test: np.ndarray,
    final_probability: np.ndarray,
    final_model: Any,
    X_train: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": PALETTE["grey_200"],
            "axes.labelcolor": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "xtick.color": PALETTE["grey_600"],
            "ytick.color": PALETTE["grey_600"],
        }
    )
    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    ax.bar(
        x - width / 2,
        [r["f1"] for r in rows],
        width,
        color=PALETTE["primary"],
        label="F1",
    )
    ax.bar(
        x + width / 2,
        [r["pr_auc"] for r in rows],
        width,
        color=PALETTE["ink"],
        label="PR-AUC",
    )
    ax.set_xticks(x, names, rotation=14, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Domain-held-out model comparison")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "url_model_comparison.png", dpi=300, facecolor="white")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6), facecolor="white")
    RocCurveDisplay.from_predictions(
        y_test,
        final_probability,
        ax=ax,
        color=PALETTE["primary"],
        name="Calibrated model",
    )
    ax.plot([0, 1], [0, 1], color=PALETTE["grey_600"], linewidth=1)
    ax.set_title("URL phishing ROC")
    fig.tight_layout()
    fig.savefig(FIGURES / "url_roc.png", dpi=300, facecolor="white")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5), facecolor="white")
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        final_probability >= 0.5,
        labels=[0, 1],
        display_labels=["Legitimate", "Phishing"],
        cmap=ListedColormap([PALETTE["grey_50"], PALETTE["primary"]]),
        colorbar=False,
        ax=ax,
    )
    ax.set_title("Domain-held-out confusion matrix")
    fig.tight_layout()
    fig.savefig(FIGURES / "url_confusion_matrix.png", dpi=300, facecolor="white")
    plt.close(fig)
    fraction_positive, mean_probability = calibration_curve(
        y_test, final_probability, n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="white")
    ax.plot(
        mean_probability,
        fraction_positive,
        marker="o",
        color=PALETTE["primary"],
        label="Isotonic calibrated model",
    )
    ax.plot([0, 1], [0, 1], color=PALETTE["ink"], linestyle="--", label="Ideal")
    ax.set(
        xlabel="Mean predicted phishing probability",
        ylabel="Observed phishing fraction",
        title="URL probability calibration",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "url_calibration.png", dpi=300, facecolor="white")
    plt.close(fig)
    estimator = final_model
    if hasattr(estimator, "named_steps"):
        estimator = estimator.named_steps.get("logisticregression", estimator)
        if (
            hasattr(final_model, "named_steps")
            and "standardscaler" in final_model.named_steps
        ):
            importance = np.abs(estimator.coef_[0])
        else:
            importance = None
    else:
        importance = getattr(estimator, "feature_importances_", None)
    if importance is None:
        from sklearn.inspection import permutation_importance

        sample = X_train.sample(min(3000, len(X_train)), random_state=SEED)
        targets = final_model.predict(sample)
        values = permutation_importance(
            final_model, sample, targets, n_repeats=3, random_state=SEED, n_jobs=-1
        ).importances_mean
        importance = np.maximum(values, 0)
    order = np.argsort(importance)[-15:]
    fig, ax = plt.subplots(figsize=(9, 6), facecolor="white")
    ax.barh(
        np.array(FEATURE_NAMES)[order],
        np.asarray(importance)[order],
        color=PALETTE["primary"],
    )
    ax.set_title("Top URL feature contributions")
    ax.set_xlabel("Importance (model scale)")
    fig.tight_layout()
    fig.savefig(FIGURES / "url_feature_importance.png", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    for path in (ARTIFACTS, METRICS, TABLES, FIGURES):
        path.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA)
    frame = frame[frame["split"].isin(["train", "test"])].dropna(
        subset=["url", "registered_domain"]
    )
    frame["target"] = (frame["binary_label"] == "phishing").astype(int)
    train = frame[frame.split == "train"].copy()
    test = frame[frame.split == "test"].copy()
    overlap = set(train.registered_domain) & set(test.registered_domain)
    if overlap:
        raise RuntimeError(
            f"Task 2 registered-domain split overlaps: {len(overlap)} domains"
        )
    # Bounded CPU subset: sample rows while retaining domain IDs for grouped CV.
    if len(train) > MAX_TRAIN_ROWS:
        train = train.groupby("target", group_keys=False).sample(
            n=MAX_TRAIN_ROWS // 2, random_state=SEED
        )
    extractor = URLFeatureExtractor()
    X_all = extractor.transform(train.url.reset_index(drop=True))
    y_all = train.target.to_numpy()
    groups = train.registered_domain.to_numpy()
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit_idx, calibration_idx = next(split.split(X_all, y_all, groups))
    X_fit, y_fit, g_fit = X_all.iloc[fit_idx], y_all[fit_idx], groups[fit_idx]
    X_cal, y_cal = X_all.iloc[calibration_idx], y_all[calibration_idx]
    X_test = extractor.transform(test.url.reset_index(drop=True))
    y_test = test.target.to_numpy()
    candidates = _candidate_models(y_fit)
    cv = GroupKFold(n_splits=3)
    cv_rows: dict[str, dict[str, float]] = {}
    for name, candidate in candidates.items():
        started = time.perf_counter()
        f1_scores: list[float] = []
        pr_scores: list[float] = []
        for tr, va in cv.split(X_fit, y_fit, g_fit):
            fitted = joblib.clone(candidate) if hasattr(joblib, "clone") else None
            if fitted is None:
                from sklearn.base import clone

                fitted = clone(candidate)
            fitted.fit(X_fit.iloc[tr], y_fit[tr])
            probabilities = _probability(fitted, X_fit.iloc[va])
            f1_scores.append(float(f1_score(y_fit[va], probabilities >= 0.5)))
            pr_scores.append(float(average_precision_score(y_fit[va], probabilities)))
        cv_rows[name] = {
            "group_cv_f1_mean": float(np.mean(f1_scores)),
            "group_cv_f1_std": float(np.std(f1_scores)),
            "group_cv_pr_auc_mean": float(np.mean(pr_scores)),
            "group_cv_pr_auc_std": float(np.std(pr_scores)),
            "group_cv_seconds": float(time.perf_counter() - started),
        }
        print(
            f"Group CV {name}: F1={np.mean(f1_scores):.4f}, PR-AUC={np.mean(pr_scores):.4f}",
            flush=True,
        )
    # Select by group-CV PR-AUC, then fit each candidate once for held-out comparison.
    selected_name = max(cv_rows, key=lambda name: cv_rows[name]["group_cv_pr_auc_mean"])
    comparison: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    for name, candidate in candidates.items():
        candidate.fit(X_fit, y_fit)
        fitted_models[name] = candidate
        prob = _probability(candidate, X_test)
        row = {"model": name, **cv_rows[name], **_metrics(y_test, prob)}
        comparison.append(row)
        print(
            f"Domain test {name}: F1={row['f1']:.4f}, PR-AUC={row['pr_auc']:.4f}",
            flush=True,
        )
    best = fitted_models[selected_name]
    # Isotonic calibration uses domains held apart from the fit subset.
    calibration_raw = _probability(best, X_cal)
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
        calibration_raw, y_cal
    )
    raw_test = _probability(best, X_test)
    calibrated_test = np.asarray(calibrator.predict(raw_test))
    selected_metrics = _metrics(y_test, calibrated_test)
    selected_metrics.update(
        {
            "model": selected_name,
            "calibration": "isotonic; separate registered-domain calibration subset",
            "test_brier_score": float(brier_score_loss(y_test, calibrated_test)),
            "calibration_subset_brier_score": float(
                brier_score_loss(y_cal, calibrator.predict(calibration_raw))
            ),
            "raw_probability_metrics": _metrics(y_test, raw_test),
            "train_rows_sampled": int(len(train)),
            "train_fit_rows": int(len(X_fit)),
            "calibration_rows": int(len(X_cal)),
            "test_rows": int(len(test)),
            "registered_domain_overlap": 0,
            "group_cv_folds": 3,
            "seed": SEED,
        }
    )
    # Random row-split sanity check on training data illustrates domain leakage optimism.
    random_split = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    rnd_train, rnd_test = next(random_split.split(X_all, y_all))
    from sklearn.base import clone

    random_model = clone(candidates[selected_name]).fit(
        X_all.iloc[rnd_train], y_all[rnd_train]
    )
    random_prob = _probability(random_model, X_all.iloc[rnd_test])
    random_result = _metrics(y_all[rnd_test], random_prob)
    random_domains = set(groups[rnd_train]) & set(groups[rnd_test])
    selected_metrics["leakage_sanity"] = {
        "random_row_split": random_result,
        "domain_grouped_test": _metrics(y_test, calibrated_test),
        "random_minus_domain_f1": float(random_result["f1"] - selected_metrics["f1"]),
        "random_split_shared_domains": len(random_domains),
        "interpretation": "Random-row split is an intentionally optimistic leakage diagnostic; same registered domains may appear in both partitions.",
    }
    pd.DataFrame(comparison).to_csv(TABLES / "url_model_comparison.csv", index=False)
    (METRICS / "url_metrics.json").write_text(
        json.dumps({"comparison": comparison, "selected": selected_metrics}, indent=2),
        encoding="utf-8",
    )
    joblib.dump(
        {
            "model": best,
            "calibrator": calibrator,
            "model_name": selected_name,
            "feature_names": list(FEATURE_NAMES),
            "threshold": 0.5,
            "calibration": "isotonic",
            "background": X_fit.sample(min(150, len(X_fit)), random_state=SEED),
        },
        ARTIFACTS / "url_detector.joblib",
        compress=3,
    )
    joblib.dump(
        {"models": fitted_models, "selected": selected_name},
        ARTIFACTS / "url_candidates.joblib",
        compress=3,
    )
    _save_figures(comparison, y_test, calibrated_test, best, X_fit)
    print(
        json.dumps({"selected": selected_name, "metrics": selected_metrics}, indent=2)
    )


if __name__ == "__main__":
    main()
