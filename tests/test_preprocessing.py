"""Verification tests for BrandPulse AI Phase 2 data audit and preprocessing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocessing import (
    audit_dataset,
    clean_text,
    preprocess_dataframe,
    run_preprocessing_pipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "texts.csv"
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed_texts.csv"


def test_noise_removal_and_lemmatization() -> None:
    """Verify URL, mention, hashtag handling, lowercasing, and lemmatization."""
    assert clean_text("running") == "run"
    noisy = "Check https://example.com @BrandPulse #CustomerCare works GREAT!!!"
    cleaned = clean_text(noisy)
    assert "http" not in cleaned
    assert "example" not in cleaned
    assert "brandpulse" not in cleaned
    assert "#" not in cleaned
    assert "customercare" in cleaned
    assert "work" in cleaned
    assert "great" in cleaned


def test_negation_preservation() -> None:
    """Verify explicit and contracted negations survive stop-word filtering."""
    cases = [
        "The new update is not useful.",
        "Support didn't solve my issue quickly.",
        "The app isn't fast.",
        "I cannot export records.",
        "No errors occurred and it never crashed.",
    ]
    for text in cases:
        tokens = set(clean_text(text).split())
        assert tokens & {"not", "no", "never"}, f"Negation lost for: {text} -> {tokens}"


def test_dataset_audit_and_processed_integrity() -> None:
    """Verify dataset counts, group isolation, and zero alterations across splits/labels."""
    raw_df = pd.read_csv(RAW_CSV)
    audit = audit_dataset(raw_df)

    assert audit["total_records"] == 120
    assert audit["missing_values"] == {c: 0 for c in raw_df.columns}
    assert audit["duplicate_rows"] == 0
    assert audit["duplicate_texts"] == 0
    assert audit["unique_group_ids"] == 30
    assert audit["groups_spanning_multiple_splits"] == 0
    assert audit["label_distribution"] == {"positive": 40, "negative": 40, "neutral": 40}
    assert audit["split_distribution"] == {"train": 72, "validation": 24, "test": 24}

    processed_df, _ = run_preprocessing_pipeline(RAW_CSV, PROCESSED_CSV)
    assert PROCESSED_CSV.exists()
    assert len(processed_df) == 120
    assert raw_df["text_id"].equals(processed_df["text_id"])
    assert raw_df["group_id"].equals(processed_df["group_id"])
    assert raw_df["label"].equals(processed_df["label"])
    assert raw_df["split"].equals(processed_df["split"])
    assert (processed_df["cleaned_text"].str.strip() != "").all()

    # Re-running preprocess_dataframe should be deterministic.
    reprocessed = preprocess_dataframe(raw_df)
    assert reprocessed["cleaned_text"].equals(processed_df["cleaned_text"])


if __name__ == "__main__":
    test_noise_removal_and_lemmatization()
    test_negation_preservation()
    test_dataset_audit_and_processed_integrity()
    print("All Phase 2 preprocessing verification tests passed.")
