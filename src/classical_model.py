"""Classical NLP pipeline (TF-IDF + Logistic Regression) for BrandPulse AI."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB

from src.preprocessing import clean_text

CLASS_ORDER: tuple[str, ...] = ("negative", "neutral", "positive")
FEATURE_COLUMN = "cleaned_text"
TARGET_COLUMN = "label"
EXCLUDED_COLUMNS: tuple[str, ...] = ("text_id", "group_id", "split", "label")
RANDOM_STATE = 42


@dataclass(frozen=True)
class CandidateConfig:
    """Hyperparameter candidate evaluated strictly on train -> validation."""

    ngram_range: tuple[int, int]
    min_df: int
    sublinear_tf: bool
    alpha: float


DEFAULT_CANDIDATES: tuple[CandidateConfig, ...] = (
    CandidateConfig(ngram_range=(1, 1), min_df=1, sublinear_tf=False, alpha=1.0),
    CandidateConfig(ngram_range=(1, 1), min_df=1, sublinear_tf=False, alpha=0.2),
    CandidateConfig(ngram_range=(1, 1), min_df=1, sublinear_tf=False, alpha=5.0),
    CandidateConfig(ngram_range=(1, 2), min_df=1, sublinear_tf=False, alpha=1.0),
    CandidateConfig(ngram_range=(1, 2), min_df=2, sublinear_tf=False, alpha=1.0),
)
DEFAULT_NB_ALPHAS: tuple[float, ...] = (1.0, 0.5, 0.1, 2.0)


def _build_logistic_regression(alpha: float) -> LogisticRegression:
    """Instantiate LogisticRegression cleanly across scikit-learn 1.10+ and older releases."""
    params = inspect.signature(LogisticRegression).parameters
    kwargs: dict[str, Any] = {"max_iter": 1000, "random_state": RANDOM_STATE}
    if "alpha" in params:
        kwargs["alpha"] = alpha
    else:
        kwargs["C"] = 1.0 / alpha
    return LogisticRegression(**kwargs)


def load_processed_splits(
    processed_csv_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed CSV and verify strict 72/24/24 split and zero group leakage."""
    df = pd.read_csv(processed_csv_path)
    required = {"text_id", "group_id", "text", "cleaned_text", "label", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Processed dataset missing columns: {sorted(missing)}")

    if int((df.groupby("group_id")["split"].nunique() > 1).sum()) != 0:
        raise ValueError("Data leakage detected: a group_id spans multiple splits")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if (len(train_df), len(val_df), len(test_df)) != (72, 24, 24):
        raise ValueError(
            f"Unexpected split sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    return df, train_df, val_df, test_df


def evaluate_predictions(
    y_true: pd.Series | list[str] | np.ndarray,
    y_pred: pd.Series | list[str] | np.ndarray,
    labels: tuple[str, ...] = CLASS_ORDER,
) -> dict[str, Any]:
    """Compute Accuracy, macro/per-class Precision/Recall/F1, report, and confusion matrix."""
    label_list = list(labels)
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_list, average="macro", zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, labels=label_list, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, labels=label_list, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_list)

    return {
        "n": int(len(y_true)),
        "labels": label_list,
        "accuracy": round(acc, 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": cm.tolist(),
    }


def _fit_candidate(
    train_df: pd.DataFrame, config: CandidateConfig
) -> tuple[TfidfVectorizer, LogisticRegression]:
    """Fit TF-IDF and Logistic Regression strictly on training text only."""
    vectorizer = TfidfVectorizer(
        lowercase=False,
        ngram_range=config.ngram_range,
        min_df=config.min_df,
        sublinear_tf=config.sublinear_tf,
    )
    x_train = vectorizer.fit_transform(train_df[FEATURE_COLUMN])
    y_train = train_df[TARGET_COLUMN]

    model = _build_logistic_regression(alpha=config.alpha)
    model.fit(x_train, y_train)
    return vectorizer, model


def select_and_train_classical_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    candidates: tuple[CandidateConfig, ...] = DEFAULT_CANDIDATES,
) -> tuple[TfidfVectorizer, LogisticRegression, dict[str, Any], list[dict[str, Any]]]:
    """Select TF-IDF + Logistic Regression hyperparameters using train -> validation only."""
    trials: list[dict[str, Any]] = []
    best_bundle: tuple[tuple[float, float, int], TfidfVectorizer, LogisticRegression, dict[str, Any]] | None = None

    for cfg in candidates:
        vectorizer, model = _fit_candidate(train_df, cfg)
        x_val = vectorizer.transform(val_df[FEATURE_COLUMN])
        val_pred = model.predict(x_val)
        val_metrics = evaluate_predictions(val_df[TARGET_COLUMN], val_pred)

        trial_record = {
            "ngram_range": list(cfg.ngram_range),
            "min_df": cfg.min_df,
            "sublinear_tf": cfg.sublinear_tf,
            "alpha": cfg.alpha,
            "vocab_size": len(vectorizer.vocabulary_),
            "val_accuracy": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
        }
        trials.append(trial_record)

        # Maximize validation macro-F1 then accuracy; prefer smaller vocabulary on ties.
        rank_key = (val_metrics["f1_macro"], val_metrics["accuracy"], -len(vectorizer.vocabulary_))
        if best_bundle is None or rank_key > best_bundle[0]:
            best_bundle = (rank_key, vectorizer, model, trial_record)

    assert best_bundle is not None
    _, best_vectorizer, best_model, best_config = best_bundle
    return best_vectorizer, best_model, best_config, trials


def _relative_luminance(rgba: tuple[float, ...]) -> float:
    """Compute WCAG relative luminance for an RGBA color tuple in [0, 1]."""

    def _linearize(channel: float) -> float:
        return channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4

    r, g, b = float(rgba[0]), float(rgba[1]), float(rgba[2])
    return 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)


def plot_confusion_matrix_figure(
    cm: list[list[int]] | np.ndarray,
    labels: tuple[str, ...] | list[str],
    title: str,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Render a high-contrast BrandPulse dark-navy/cyan confusion matrix heatmap."""
    matrix = np.asarray(cm, dtype=int)
    vmax = max(int(matrix.max()), 1)

    bp_cmap = LinearSegmentedColormap.from_list(
        "brandpulse_navy_cyan",
        ["#0F223D", "#153D6E", "#195F9E", "#0EA5E9", "#38BDF8"],
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.8), facecolor="#07101D")
    ax.set_facecolor("#0F223D")

    im = ax.imshow(matrix, cmap=bp_cmap, vmin=0, vmax=vmax, aspect="equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.05)
    cbar.locator = MaxNLocator(integer=True)
    cbar.update_ticks()
    cbar.outline.set_edgecolor("#2B4C7E")
    cbar.outline.set_linewidth(1.2)
    cbar.ax.yaxis.set_tick_params(color="#94A3B8", labelsize=10.5)
    cbar.set_label("Sample Count", color="#CBD5E1", fontsize=10.5, labelpad=10)
    plt.setp(cbar.ax.get_yticklabels(), color="#E2E8F0")

    tick_labels = [lbl.title() for lbl in labels]
    n_cls = len(labels)
    ax.set_xticks(range(n_cls))
    ax.set_yticks(range(n_cls))
    ax.set_xticklabels(tick_labels, color="#F8FAFC", fontsize=11.5, fontweight="bold")
    ax.set_yticklabels(tick_labels, color="#F8FAFC", fontsize=11.5, fontweight="bold")
    ax.tick_params(axis="both", which="major", colors="#94A3B8", pad=8)

    # Crisp cell boundaries so zero-valued adjacent tiles remain visually distinct.
    ax.set_xticks(np.arange(n_cls + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_cls + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#2B4C7E", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlabel("Predicted Sentiment", color="#CBD5E1", fontsize=11.5, fontweight="bold", labelpad=12)
    ax.set_ylabel("True Sentiment", color="#CBD5E1", fontsize=11.5, fontweight="bold", labelpad=12)
    ax.set_title(title, color="#F8FAFC", fontsize=13.5, fontweight="bold", pad=16)

    light_lum = _relative_luminance((0.973, 0.980, 0.988, 1.0))  # #F8FAFC
    dark_lum = _relative_luminance((0.016, 0.063, 0.122, 1.0))   # #04101F

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = int(matrix[i, j])
            cell_rgba = im.cmap(im.norm(val))
            cell_lum = _relative_luminance(cell_rgba)
            contrast_light = (light_lum + 0.05) / (cell_lum + 0.05)
            contrast_dark = (cell_lum + 0.05) / (dark_lum + 0.05)
            txt_color = "#F8FAFC" if contrast_light >= contrast_dark else "#04101F"
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color=txt_color,
                fontsize=18,
                fontweight="bold",
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#2B4C7E")
        spine.set_linewidth(1.5)

    fig.tight_layout(pad=1.4)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.25)
    return fig


def save_classical_artifacts(
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
    metrics_payload: dict[str, Any],
    predictions_df: pd.DataFrame,
    models_dir: str | Path,
    results_dir: str | Path,
) -> dict[str, str]:
    """Persist TF-IDF vectorizer, Logistic Regression model, metrics, predictions, and plots."""
    m_dir = Path(models_dir)
    r_dir = Path(results_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    vec_path = m_dir / "tfidf_vectorizer.joblib"
    model_path = m_dir / "logistic_regression.joblib"
    metrics_path = r_dir / "classical_metrics.json"
    preds_path = r_dir / "classical_predictions.csv"
    cm_val_path = r_dir / "classical_confusion_matrix_validation.png"
    cm_test_path = r_dir / "classical_confusion_matrix_test.png"

    joblib.dump(vectorizer, vec_path)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    predictions_df.to_csv(preds_path, index=False)

    fig_val = plot_confusion_matrix_figure(
        metrics_payload["validation"]["confusion_matrix"],
        CLASS_ORDER,
        "TF-IDF + Logistic Regression — Validation Confusion Matrix",
        cm_val_path,
    )
    plt.close(fig_val)

    fig_test = plot_confusion_matrix_figure(
        metrics_payload["test"]["confusion_matrix"],
        CLASS_ORDER,
        "TF-IDF + Logistic Regression — Test Confusion Matrix",
        cm_test_path,
    )
    plt.close(fig_test)

    return {
        "vectorizer": str(vec_path),
        "model": str(model_path),
        "metrics": str(metrics_path),
        "predictions": str(preds_path),
        "cm_validation": str(cm_val_path),
        "cm_test": str(cm_test_path),
    }


def load_classical_artifacts(models_dir: str | Path) -> tuple[TfidfVectorizer, LogisticRegression]:
    """Load saved TF-IDF vectorizer and Logistic Regression model from disk."""
    m_dir = Path(models_dir)
    vectorizer = joblib.load(m_dir / "tfidf_vectorizer.joblib")
    model = joblib.load(m_dir / "logistic_regression.joblib")
    return vectorizer, model


def _predict_with_vectorizer(
    texts: list[str],
    vectorizer: TfidfVectorizer,
    model: Any,
) -> list[dict[str, Any]]:
    """Preprocess raw inputs, transform with fitted TF-IDF, and format class predictions."""
    cleaned = [clean_text(t) for t in texts]
    features = vectorizer.transform(cleaned)
    preds = model.predict(features)
    probs = model.predict_proba(features)
    model_classes = list(model.classes_)

    results: list[dict[str, Any]] = []
    for raw_t, clean_t, pred_lbl, prob_row in zip(texts, cleaned, preds, probs):
        prob_map = {cls: round(float(p), 4) for cls, p in zip(model_classes, prob_row)}
        results.append(
            {
                "text": raw_t,
                "cleaned_text": clean_t,
                "predicted_label": str(pred_lbl),
                "confidence": round(float(max(prob_row)), 4),
                "probabilities": prob_map,
            }
        )
    return results


def predict_classical(
    texts: list[str],
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
) -> list[dict[str, Any]]:
    """Preprocess raw inputs and predict sentiment labels + class probabilities."""
    return _predict_with_vectorizer(texts, vectorizer, model)


def train_and_evaluate_classical(
    processed_csv_path: str | Path,
    models_dir: str | Path,
    results_dir: str | Path,
) -> dict[str, Any]:
    """Execute full leakage-free Classical NLP workflow: tune on val, test once, and persist outputs."""
    full_df, train_df, val_df, test_df = load_processed_splits(processed_csv_path)

    vectorizer, model, best_config, tuning_trials = select_and_train_classical_model(
        train_df, val_df
    )

    x_train = vectorizer.transform(train_df[FEATURE_COLUMN])
    x_val = vectorizer.transform(val_df[FEATURE_COLUMN])
    x_test = vectorizer.transform(test_df[FEATURE_COLUMN])

    train_metrics = evaluate_predictions(train_df[TARGET_COLUMN], model.predict(x_train))
    val_metrics = evaluate_predictions(val_df[TARGET_COLUMN], model.predict(x_val))
    test_metrics = evaluate_predictions(test_df[TARGET_COLUMN], model.predict(x_test))

    # Generate full predictions table using only the fitted transform (no refit).
    x_all = vectorizer.transform(full_df[FEATURE_COLUMN])
    all_preds = model.predict(x_all)
    all_probs = model.predict_proba(x_all)
    prob_df = pd.DataFrame(all_probs, columns=[f"prob_{c}" for c in model.classes_])

    predictions_df = pd.concat(
        [
            full_df[["text_id", "group_id", "split", "label", "text", "cleaned_text"]],
            pd.Series(all_preds, name="predicted_label"),
            prob_df,
        ],
        axis=1,
    )

    model_params = model.get_params()
    metrics_payload: dict[str, Any] = {
        "model_name": "TF-IDF + Logistic Regression",
        "feature_column": FEATURE_COLUMN,
        "target_column": TARGET_COLUMN,
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "split_sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "tfidf_config": {
            "lowercase": False,
            "ngram_range": list(vectorizer.ngram_range),
            "min_df": vectorizer.min_df,
            "sublinear_tf": vectorizer.sublinear_tf,
            "vocab_size": len(vectorizer.vocabulary_),
            "idf_fitted_on": "train_only",
        },
        "logistic_regression_config": {
            "solver": model_params.get("solver"),
            "max_iter": model_params.get("max_iter"),
            "random_state": model_params.get("random_state"),
            "alpha": model_params.get("alpha", None),
            "C": model_params.get("C", None),
            "classes": [str(c) for c in model.classes_],
        },
        "selected_candidate": best_config,
        "validation_tuning_trials": tuning_trials,
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
    }

    artifact_paths = save_classical_artifacts(
        vectorizer=vectorizer,
        model=model,
        metrics_payload=metrics_payload,
        predictions_df=predictions_df,
        models_dir=models_dir,
        results_dir=results_dir,
    )

    return {
        "metrics": metrics_payload,
        "artifacts": artifact_paths,
        "predictions_df": predictions_df,
    }


def _verify_train_only_vectorizer(
    vectorizer: TfidfVectorizer, train_df: pd.DataFrame
) -> None:
    """Confirm a loaded TF-IDF vectorizer is fitted strictly on the training split only."""
    if not hasattr(vectorizer, "vocabulary_") or not hasattr(vectorizer, "idf_"):
        raise ValueError("Loaded TF-IDF vectorizer is not fitted.")

    ref_vectorizer = TfidfVectorizer(
        lowercase=vectorizer.lowercase,
        ngram_range=vectorizer.ngram_range,
        min_df=vectorizer.min_df,
        sublinear_tf=vectorizer.sublinear_tf,
    ).fit(train_df[FEATURE_COLUMN])
    if set(vectorizer.vocabulary_.keys()) != set(ref_vectorizer.vocabulary_.keys()):
        raise ValueError(
            "TF-IDF vectorizer vocabulary does not match train-only vocabulary."
        )


def select_and_train_naive_bayes(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    alphas: tuple[float, ...] = DEFAULT_NB_ALPHAS,
) -> tuple[MultinomialNB, dict[str, Any], list[dict[str, Any]]]:
    """Train MultinomialNB strictly on train TF-IDF features and select alpha on validation."""
    _verify_train_only_vectorizer(vectorizer, train_df)
    x_train = vectorizer.transform(train_df[FEATURE_COLUMN])
    y_train = train_df[TARGET_COLUMN]
    x_val = vectorizer.transform(val_df[FEATURE_COLUMN])
    y_val = val_df[TARGET_COLUMN]

    trials: list[dict[str, Any]] = []
    best_bundle: tuple[tuple[float, float, float], MultinomialNB, dict[str, Any]] | None = None

    for alpha in alphas:
        model = MultinomialNB(alpha=alpha)
        model.fit(x_train, y_train)
        val_pred = model.predict(x_val)
        val_metrics = evaluate_predictions(y_val, val_pred)

        trial_record = {
            "alpha": float(alpha),
            "fit_prior": bool(model.fit_prior),
            "vocab_size": len(vectorizer.vocabulary_),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision_macro": val_metrics["precision_macro"],
            "val_recall_macro": val_metrics["recall_macro"],
            "val_f1_macro": val_metrics["f1_macro"],
        }
        trials.append(trial_record)

        rank_key = (
            val_metrics["f1_macro"],
            val_metrics["accuracy"],
            val_metrics["precision_macro"],
        )
        if best_bundle is None or rank_key > best_bundle[0]:
            best_bundle = (rank_key, model, trial_record)

    assert best_bundle is not None
    _, best_model, best_config = best_bundle
    return best_model, best_config, trials


def save_naive_bayes_artifacts(
    model: MultinomialNB,
    metrics_payload: dict[str, Any],
    predictions_df: pd.DataFrame,
    models_dir: str | Path,
    results_dir: str | Path,
) -> dict[str, str]:
    """Persist MultinomialNB artifacts separately without touching Logistic Regression files."""
    m_dir = Path(models_dir)
    r_dir = Path(results_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    model_path = m_dir / "naive_bayes.joblib"
    metrics_path = r_dir / "naive_bayes_metrics.json"
    preds_path = r_dir / "naive_bayes_predictions.csv"
    cm_val_path = r_dir / "naive_bayes_confusion_matrix_validation.png"
    cm_test_path = r_dir / "naive_bayes_confusion_matrix_test.png"

    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    predictions_df.to_csv(preds_path, index=False)

    fig_val = plot_confusion_matrix_figure(
        metrics_payload["validation"]["confusion_matrix"],
        CLASS_ORDER,
        "TF-IDF + Multinomial Naive Bayes — Validation Confusion Matrix",
        cm_val_path,
    )
    plt.close(fig_val)

    fig_test = plot_confusion_matrix_figure(
        metrics_payload["test"]["confusion_matrix"],
        CLASS_ORDER,
        "TF-IDF + Multinomial Naive Bayes — Test Confusion Matrix",
        cm_test_path,
    )
    plt.close(fig_test)

    return {
        "model": str(model_path),
        "metrics": str(metrics_path),
        "predictions": str(preds_path),
        "cm_validation": str(cm_val_path),
        "cm_test": str(cm_test_path),
    }


def load_naive_bayes_artifacts(
    models_dir: str | Path,
) -> tuple[TfidfVectorizer, MultinomialNB]:
    """Load the existing shared TF-IDF vectorizer and saved MultinomialNB model."""
    m_dir = Path(models_dir)
    vectorizer = joblib.load(m_dir / "tfidf_vectorizer.joblib")
    model = joblib.load(m_dir / "naive_bayes.joblib")
    return vectorizer, model


def predict_naive_bayes(
    texts: list[str],
    vectorizer: TfidfVectorizer,
    model: MultinomialNB,
) -> list[dict[str, Any]]:
    """Preprocess raw inputs and predict sentiment using TF-IDF + MultinomialNB."""
    return _predict_with_vectorizer(texts, vectorizer, model)


def train_and_evaluate_naive_bayes(
    processed_csv_path: str | Path,
    models_dir: str | Path,
    results_dir: str | Path,
    alphas: tuple[float, ...] = DEFAULT_NB_ALPHAS,
) -> dict[str, Any]:
    """Train and evaluate MultinomialNB using the existing fitted TF-IDF vectorizer only."""
    m_dir = Path(models_dir)
    vectorizer_path = m_dir / "tfidf_vectorizer.joblib"
    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Existing fitted TF-IDF vectorizer not found at '{vectorizer_path}'."
        )

    full_df, train_df, val_df, test_df = load_processed_splits(processed_csv_path)
    vectorizer: TfidfVectorizer = joblib.load(vectorizer_path)

    model, best_config, tuning_trials = select_and_train_naive_bayes(
        train_df=train_df,
        val_df=val_df,
        vectorizer=vectorizer,
        alphas=alphas,
    )

    x_train = vectorizer.transform(train_df[FEATURE_COLUMN])
    x_val = vectorizer.transform(val_df[FEATURE_COLUMN])
    x_test = vectorizer.transform(test_df[FEATURE_COLUMN])

    train_metrics = evaluate_predictions(train_df[TARGET_COLUMN], model.predict(x_train))
    val_metrics = evaluate_predictions(val_df[TARGET_COLUMN], model.predict(x_val))
    test_metrics = evaluate_predictions(test_df[TARGET_COLUMN], model.predict(x_test))

    x_all = vectorizer.transform(full_df[FEATURE_COLUMN])
    all_preds = model.predict(x_all)
    all_probs = model.predict_proba(x_all)
    prob_df = pd.DataFrame(all_probs, columns=[f"prob_{c}" for c in model.classes_])

    predictions_df = pd.concat(
        [
            full_df[["text_id", "group_id", "split", "label", "text", "cleaned_text"]],
            pd.Series(all_preds, name="predicted_label"),
            prob_df,
        ],
        axis=1,
    )

    model_params = model.get_params()
    metrics_payload: dict[str, Any] = {
        "model_name": "TF-IDF + Multinomial Naive Bayes",
        "feature_column": FEATURE_COLUMN,
        "target_column": TARGET_COLUMN,
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "split_sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "tfidf_config": {
            "reused_existing_vectorizer": "models/tfidf_vectorizer.joblib",
            "lowercase": vectorizer.lowercase,
            "ngram_range": list(vectorizer.ngram_range),
            "min_df": vectorizer.min_df,
            "sublinear_tf": vectorizer.sublinear_tf,
            "vocab_size": len(vectorizer.vocabulary_),
            "idf_fitted_on": "train_only",
        },
        "naive_bayes_config": {
            "classifier": "MultinomialNB",
            "alpha": model_params.get("alpha"),
            "fit_prior": model_params.get("fit_prior"),
            "class_prior": model_params.get("class_prior"),
            "classes": [str(c) for c in model.classes_],
        },
        "selected_candidate": best_config,
        "validation_tuning_trials": tuning_trials,
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
    }

    artifact_paths = save_naive_bayes_artifacts(
        model=model,
        metrics_payload=metrics_payload,
        predictions_df=predictions_df,
        models_dir=models_dir,
        results_dir=results_dir,
    )

    return {
        "metrics": metrics_payload,
        "artifacts": artifact_paths,
        "predictions_df": predictions_df,
    }


def build_classical_comparison(
    classical_metrics_path: str | Path,
    naive_bayes_metrics_path: str | Path,
    results_dir: str | Path,
    lstm_metrics_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create separate Classical comparison CSV/JSON comparing Logistic Regression vs. Naive Bayes."""
    lr_payload = json.loads(Path(classical_metrics_path).read_text(encoding="utf-8"))
    nb_payload = json.loads(Path(naive_bayes_metrics_path).read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    for model_label, payload in [
        ("TF-IDF + Logistic Regression", lr_payload),
        ("TF-IDF + Multinomial Naive Bayes", nb_payload),
    ]:
        for split_name in ("train", "validation", "test"):
            m = payload[split_name]
            rows.append(
                {
                    "model": model_label,
                    "split": split_name,
                    "n": m["n"],
                    "accuracy": m["accuracy"],
                    "precision_macro": m["precision_macro"],
                    "recall_macro": m["recall_macro"],
                    "f1_macro": m["f1_macro"],
                }
            )

    comp_df = pd.DataFrame(rows)
    r_dir = Path(results_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    csv_path = r_dir / "classical_model_comparison.csv"
    json_path = r_dir / "classical_model_comparison.json"

    comp_df.to_csv(csv_path, index=False)

    payload_out: dict[str, Any] = {
        "splits_compared": ["train", "validation", "test"],
        "class_order": list(CLASS_ORDER),
        "records": rows,
        "validation_confusion_matrices": {
            "tfidf_logistic_regression": lr_payload["validation"]["confusion_matrix"],
            "tfidf_multinomial_naive_bayes": nb_payload["validation"]["confusion_matrix"],
        },
        "test_confusion_matrices": {
            "tfidf_logistic_regression": lr_payload["test"]["confusion_matrix"],
            "tfidf_multinomial_naive_bayes": nb_payload["test"]["confusion_matrix"],
        },
    }
    if lstm_metrics_path is not None and Path(lstm_metrics_path).exists():
        lstm_payload = json.loads(Path(lstm_metrics_path).read_text(encoding="utf-8"))
        payload_out["lstm_test_reference"] = {
            "model": "TensorFlow/Keras LSTM",
            "split": "test",
            "n": lstm_payload["test"]["n"],
            "accuracy": lstm_payload["test"]["accuracy"],
            "precision_macro": lstm_payload["test"]["precision_macro"],
            "recall_macro": lstm_payload["test"]["recall_macro"],
            "f1_macro": lstm_payload["test"]["f1_macro"],
        }

    json_path.write_text(json.dumps(payload_out, indent=2), encoding="utf-8")
    return {
        "comparison_df": comp_df,
        "comparison_payload": payload_out,
        "artifacts": {
            "csv": str(csv_path),
            "json": str(json_path),
        },
    }
