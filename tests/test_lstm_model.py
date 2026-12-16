"""Verification tests for BrandPulse AI Phase 4 Deep Learning LSTM & comparison."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.classical_model import CLASS_ORDER, load_processed_splits
from src.lstm_model import (
    OOV_TOKEN,
    build_model_comparison,
    encode_and_pad,
    fit_train_tokenizer,
    load_lstm_artifacts,
    predict_lstm,
    train_and_evaluate_lstm,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed_texts.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def test_lstm_pipeline_no_leakage_and_reload() -> None:
    """Verify train-only tokenizer, padding consistency, reload determinism, and comparison."""
    _, train_df, val_df, test_df = load_processed_splits(PROCESSED_CSV)
    assert len(train_df) == 72 and len(val_df) == 24 and len(test_df) == 24

    output = train_and_evaluate_lstm(PROCESSED_CSV, MODELS_DIR, RESULTS_DIR)
    comp = build_model_comparison(
        RESULTS_DIR / "classical_metrics.json",
        RESULTS_DIR / "lstm_metrics.json",
        RESULTS_DIR,
    )

    for key in (
        "model",
        "tokenizer",
        "config",
        "metrics",
        "predictions",
        "training_curves",
        "cm_validation",
        "cm_test",
    ):
        assert Path(output["artifacts"][key]).exists(), f"Missing LSTM artifact: {key}"

    for key in ("csv", "json", "chart"):
        assert Path(comp["artifacts"][key]).exists(), f"Missing comparison artifact: {key}"

    model, tokenizer, cfg = load_lstm_artifacts(MODELS_DIR)
    train_only_tok = fit_train_tokenizer(train_df["cleaned_text"])
    assert tokenizer.word_index == train_only_tok.word_index
    assert tokenizer.word_index[OOV_TOKEN] == 1
    for unseen in ("billing", "search", "export", "helpful", "irrelevant", "slow"):
        assert unseen not in tokenizer.word_index

    max_len = int(cfg["max_seq_len"])
    x_tr = encode_and_pad(train_df["cleaned_text"], tokenizer, max_len)
    x_va = encode_and_pad(val_df["cleaned_text"], tokenizer, max_len)
    x_te = encode_and_pad(test_df["cleaned_text"], tokenizer, max_len)
    assert x_tr.shape == (72, max_len)
    assert x_va.shape == (24, max_len)
    assert x_te.shape == (24, max_len)

    # Verify reloaded Keras model reproduces saved test probabilities & predictions identically.
    reloaded_probs = model(x_te, training=False).numpy()
    reloaded_preds = [CLASS_ORDER[int(i)] for i in np.argmax(reloaded_probs, axis=1)]

    preds_df = pd.read_csv(RESULTS_DIR / "lstm_predictions.csv")
    saved_test = preds_df[preds_df["split"] == "test"].reset_index(drop=True)
    assert reloaded_preds == saved_test["predicted_label"].tolist()
    saved_prob_mat = saved_test[[f"prob_{c}" for c in CLASS_ORDER]].to_numpy()
    assert np.allclose(reloaded_probs, saved_prob_mat, atol=1e-5)

    # Verify sample inference on official PDF inputs & dataset probes.
    samples = [
        "The service was amazing!",
        "I waited 4 hours just to get a cold burger.",
        "The new update is useful.",
        "The dashboard is broken.",
    ]
    sample_preds = predict_lstm(samples, model, tokenizer, max_seq_len=max_len)
    assert len(sample_preds) == 4
    for row in sample_preds:
        assert row["predicted_label"] in CLASS_ORDER
        assert 0.0 <= row["confidence"] <= 1.0
        assert abs(sum(row["probabilities"].values()) - 1.0) < 1e-2


if __name__ == "__main__":
    test_lstm_pipeline_no_leakage_and_reload()
    print("All Phase 4 LSTM & Model Comparison verification tests passed.")
