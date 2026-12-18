"""Verification tests for BrandPulse AI Multinomial Naive Bayes pipeline."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.classical_model import (
    CLASS_ORDER,
    build_classical_comparison,
    load_naive_bayes_artifacts,
    load_processed_splits,
    predict_naive_bayes,
    train_and_evaluate_naive_bayes,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed_texts.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def test_naive_bayes_pipeline_reuses_tfidf_no_leakage() -> None:
    """Verify train-only TF-IDF reuse, zero leakage, save/reload, comparison, and inference."""
    _, train_df, val_df, test_df = load_processed_splits(PROCESSED_CSV)
    assert len(train_df) == 72 and len(val_df) == 24 and len(test_df) == 24

    source_vec_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    assert source_vec_path.exists(), f"Missing shared TF-IDF vectorizer: {source_vec_path}"
    source_vec_sha = hashlib.sha256(source_vec_path.read_bytes()).hexdigest()

    # Run training, saving, and comparison in an isolated temporary directory so
    # production models/ and results/ files are never overwritten during tests.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        tmp_models = tmp_root / "models"
        tmp_results = tmp_root / "results"
        tmp_models.mkdir(parents=True, exist_ok=True)
        tmp_results.mkdir(parents=True, exist_ok=True)

        # Fail fast if shared TF-IDF vectorizer is missing (must not refit silently).
        try:
            train_and_evaluate_naive_bayes(PROCESSED_CSV, tmp_models, tmp_results)
            raise AssertionError("Expected FileNotFoundError when tfidf_vectorizer.joblib is missing")
        except FileNotFoundError:
            pass

        tmp_vec_path = tmp_models / "tfidf_vectorizer.joblib"
        shutil.copy2(source_vec_path, tmp_vec_path)

        output = train_and_evaluate_naive_bayes(PROCESSED_CSV, tmp_models, tmp_results)
        assert hashlib.sha256(tmp_vec_path.read_bytes()).hexdigest() == source_vec_sha

        metrics = output["metrics"]
        assert metrics["split_sizes"] == {"train": 72, "validation": 24, "test": 24}
        assert metrics["test"]["labels"] == list(CLASS_ORDER)

        # Verify loaded shared vectorizer contains strictly train-only vocabulary.
        vectorizer, nb_model = load_naive_bayes_artifacts(tmp_models)
        train_only_vec = TfidfVectorizer(
            lowercase=vectorizer.lowercase,
            ngram_range=vectorizer.ngram_range,
            min_df=vectorizer.min_df,
            sublinear_tf=vectorizer.sublinear_tf,
        ).fit(train_df["cleaned_text"])
        assert set(vectorizer.vocabulary_.keys()) == set(train_only_vec.vocabulary_.keys())
        for unseen_token in ("billing", "search", "export", "helpful", "irrelevant", "slow"):
            assert unseen_token not in vectorizer.vocabulary_

        # Confirm saved artifacts exist in temp output dir and do not create LR files.
        for key in ("model", "metrics", "predictions", "cm_validation", "cm_test"):
            assert Path(output["artifacts"][key]).exists(), f"Missing NB artifact: {key}"
        assert not (tmp_models / "logistic_regression.joblib").exists()
        assert not (tmp_results / "classical_metrics.json").exists()

        # Verify reloaded MultinomialNB reproduces saved test predictions identically.
        preds_df = pd.read_csv(tmp_results / "naive_bayes_predictions.csv")
        test_preds_saved = preds_df[preds_df["split"] == "test"].reset_index(drop=True)
        reloaded_test = nb_model.predict(vectorizer.transform(test_preds_saved["cleaned_text"]))
        assert reloaded_test.tolist() == test_preds_saved["predicted_label"].tolist()

        # Verify separate classical comparison output against Logistic Regression.
        cmp = build_classical_comparison(
            RESULTS_DIR / "classical_metrics.json",
            tmp_results / "naive_bayes_metrics.json",
            tmp_results,
            lstm_metrics_path=RESULTS_DIR / "lstm_metrics.json",
        )
        assert Path(cmp["artifacts"]["csv"]).exists()
        assert Path(cmp["artifacts"]["json"]).exists()
        assert len(cmp["comparison_df"]) == 6
        assert set(cmp["comparison_df"]["model"]) == {
            "TF-IDF + Logistic Regression",
            "TF-IDF + Multinomial Naive Bayes",
        }

        # Verify sample inference outputs valid sentiment classes and normalized probabilities.
        samples = [
            "The service was amazing!",
            "I waited 4 hours just to get a cold burger.",
            "The new update is useful.",
            "The dashboard is broken.",
        ]
        preds = predict_naive_bayes(samples, vectorizer, nb_model)
        assert len(preds) == 4
        for row in preds:
            assert row["predicted_label"] in CLASS_ORDER
            assert 0.0 <= row["confidence"] <= 1.0
            assert abs(sum(row["probabilities"].values()) - 1.0) < 1e-2


def test_production_naive_bayes_artifacts_consistent() -> None:
    """Verify production Naive Bayes artifacts exist, reload cleanly, and match saved metrics."""
    for req_path in (
        MODELS_DIR / "naive_bayes.joblib",
        RESULTS_DIR / "naive_bayes_metrics.json",
        RESULTS_DIR / "naive_bayes_predictions.csv",
        RESULTS_DIR / "naive_bayes_confusion_matrix_validation.png",
        RESULTS_DIR / "naive_bayes_confusion_matrix_test.png",
        RESULTS_DIR / "classical_model_comparison.csv",
        RESULTS_DIR / "classical_model_comparison.json",
    ):
        assert req_path.exists(), f"Missing production Naive Bayes file: {req_path}"

    vectorizer, nb_model = load_naive_bayes_artifacts(MODELS_DIR)
    saved_metrics = json.loads((RESULTS_DIR / "naive_bayes_metrics.json").read_text(encoding="utf-8"))
    saved_preds = pd.read_csv(RESULTS_DIR / "naive_bayes_predictions.csv")
    test_rows = saved_preds[saved_preds["split"] == "test"].reset_index(drop=True)
    reloaded = nb_model.predict(vectorizer.transform(test_rows["cleaned_text"]))
    assert reloaded.tolist() == test_rows["predicted_label"].tolist()
    assert saved_metrics["tfidf_config"]["vocab_size"] == len(vectorizer.vocabulary_)
    assert len(saved_preds) == 120


if __name__ == "__main__":
    test_naive_bayes_pipeline_reuses_tfidf_no_leakage()
    test_production_naive_bayes_artifacts_consistent()
    print("All Naive Bayes Classical NLP verification tests passed.")
