"""Verification tests for BrandPulse AI Phase 5 dashboard backend service."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.classical_model import CLASS_ORDER
from src.dashboard_service import (
    analyze_batch_dataframe,
    analyze_single_text,
    build_simulated_feed,
    get_evaluation_summary,
    load_model_bundle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_bundle_loading_and_saved_metrics_match() -> None:
    """Verify models, tokenizers, and evaluation summary match saved Phase 3-4 files."""
    bundle = load_model_bundle(PROJECT_ROOT)
    summary = get_evaluation_summary(bundle)

    saved_cl = json.loads((PROJECT_ROOT / "results" / "classical_metrics.json").read_text(encoding="utf-8"))
    saved_dl = json.loads((PROJECT_ROOT / "results" / "lstm_metrics.json").read_text(encoding="utf-8"))
    saved_cmp = pd.read_csv(PROJECT_ROOT / "results" / "model_comparison.csv")

    assert summary["classical"]["test"] == saved_cl["test"]
    assert summary["lstm"]["test"] == saved_dl["test"]
    assert summary["comparison_df"].equals(saved_cmp)


def test_single_text_inference_and_input_validation() -> None:
    """Verify both models run consistently and invalid/empty inputs are handled gracefully."""
    bundle = load_model_bundle(PROJECT_ROOT)

    for bad_input in ("", "   ", None, "https://t.co/xyz @user !!! 1234"):
        res = analyze_single_text(bad_input, bundle)
        assert res["ok"] is False
        assert "error" in res and res["error"]

    for sample in ("The service was amazing!", "I waited 4 hours just to get a cold burger.", "The new update is useful."):
        res = analyze_single_text(sample, bundle)
        assert res["ok"] is True
        assert res["classical"]["predicted_label"] in CLASS_ORDER
        assert res["lstm"]["predicted_label"] in CLASS_ORDER
        assert abs(sum(res["classical"]["probabilities"].values()) - 1.0) < 1e-2
        assert abs(sum(res["lstm"]["probabilities"].values()) - 1.0) < 1e-2


def test_batch_csv_validation_and_simulated_feed() -> None:
    """Verify CSV upload handling and deterministic 24-hour simulated replay."""
    bundle = load_model_bundle(PROJECT_ROOT)

    assert analyze_batch_dataframe(pd.DataFrame(), bundle)["ok"] is False
    assert analyze_batch_dataframe(pd.DataFrame({"foo": ["a"], "bar": ["b"]}), bundle)["ok"] is False

    batch_df = pd.DataFrame({"text": ["The dashboard is broken.", "https://t.co/onlyurl", "The new update is useful."]})
    batch_res = analyze_batch_dataframe(batch_df, bundle)
    assert batch_res["ok"] is True
    assert batch_res["valid_rows"] == 2
    assert batch_res["skipped_rows"] == 1
    assert len(batch_res["results_df"]) == 3

    feed_all, hourly_all, dist_all = build_simulated_feed(
        bundle, model_choice="TF-IDF + Logistic Regression", split_scope="All Synthetic Texts (120)", replay_hours=24
    )
    assert len(feed_all) == 120
    assert len(hourly_all) == 24
    assert int(dist_all["count"].sum()) == 120

    feed_holdout, hourly_holdout, dist_holdout = build_simulated_feed(
        bundle, model_choice="TensorFlow/Keras LSTM", split_scope="Holdout Splits: Validation + Test (48)", replay_hours=12
    )
    assert len(hourly_holdout) == 12
    assert len(feed_holdout) == int(dist_holdout["count"].sum())
    assert 0 < len(feed_holdout) <= 48


if __name__ == "__main__":
    test_bundle_loading_and_saved_metrics_match()
    test_single_text_inference_and_input_validation()
    test_batch_csv_validation_and_simulated_feed()
    print("All Phase 5 dashboard service verification tests passed.")
