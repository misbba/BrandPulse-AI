"""Verification tests for BrandPulse AI Phase 3 Classical NLP pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from src.classical_model import (
    CLASS_ORDER,
    load_classical_artifacts,
    load_processed_splits,
    predict_classical,
    train_and_evaluate_classical,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed_texts.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def test_classical_pipeline_and_no_leakage() -> None:
    """Verify split counts, train-only TF-IDF fitting, artifact reload, and sample inference."""
    _, train_df, val_df, test_df = load_processed_splits(PROCESSED_CSV)
    assert len(train_df) == 72
    assert len(val_df) == 24
    assert len(test_df) == 24

    output = train_and_evaluate_classical(PROCESSED_CSV, MODELS_DIR, RESULTS_DIR)
    metrics = output["metrics"]

    # Confirm TF-IDF vocabulary came strictly from training split only.
    train_only_vec = TfidfVectorizer(
        lowercase=False,
        ngram_range=tuple(metrics["tfidf_config"]["ngram_range"]),
        min_df=metrics["tfidf_config"]["min_df"],
        sublinear_tf=metrics["tfidf_config"]["sublinear_tf"],
    ).fit(train_df["cleaned_text"])

    vectorizer, model = load_classical_artifacts(MODELS_DIR)
    assert set(vectorizer.vocabulary_.keys()) == set(train_only_vec.vocabulary_.keys())
    for unseen_token in ("billing", "search", "export", "helpful", "irrelevant", "slow"):
        assert unseen_token not in vectorizer.vocabulary_

    # Confirm saved artifacts exist.
    for key in ("vectorizer", "model", "metrics", "predictions", "cm_validation", "cm_test"):
        assert Path(output["artifacts"][key]).exists(), f"Missing artifact: {key}"

    saved_metrics = json.loads((RESULTS_DIR / "classical_metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["split_sizes"] == {"train": 72, "validation": 24, "test": 24}
    assert saved_metrics["test"]["labels"] == list(CLASS_ORDER)

    # Confirm reloaded model predicts cleanly on official PDF inputs & dataset samples.
    samples = [
        "The service was amazing!",
        "I waited 4 hours just to get a cold burger.",
        "The new update is useful.",
        "The dashboard is broken.",
    ]
    preds = predict_classical(samples, vectorizer, model)
    assert len(preds) == 4
    for row in preds:
        assert row["predicted_label"] in CLASS_ORDER
        assert 0.0 <= row["confidence"] <= 1.0
        assert abs(sum(row["probabilities"].values()) - 1.0) < 1e-2


if __name__ == "__main__":
    test_classical_pipeline_and_no_leakage()
    print("All Phase 3 Classical NLP verification tests passed.")
