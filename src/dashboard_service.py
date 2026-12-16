"""Backend service utilities for the BrandPulse AI Streamlit Analytics Console."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.classical_model import CLASS_ORDER, load_classical_artifacts, predict_classical
from src.lstm_model import load_lstm_artifacts, predict_lstm
from src.preprocessing import clean_text, ensure_nltk_resources


@dataclass
class BrandPulseBundle:
    """Container holding saved models, tokenizers, configs, metrics, and synthetic replay data."""

    project_root: Path
    vectorizer: Any
    classical_model: Any
    lstm_model: Any
    lstm_tokenizer: Any
    lstm_config: dict[str, Any]
    classical_metrics: dict[str, Any]
    lstm_metrics: dict[str, Any]
    baseline_metrics: dict[str, Any]
    comparison_df: pd.DataFrame
    classical_predictions_df: pd.DataFrame
    lstm_predictions_df: pd.DataFrame


def load_model_bundle(project_root: str | Path) -> BrandPulseBundle:
    """Load saved Phase 2-4 artifacts and evaluation metrics without retraining."""
    root = Path(project_root).resolve()
    ensure_nltk_resources()

    vectorizer, classical_model = load_classical_artifacts(root / "models")
    lstm_model, lstm_tokenizer, lstm_config = load_lstm_artifacts(root / "models")

    classical_metrics = json.loads((root / "results" / "classical_metrics.json").read_text(encoding="utf-8"))
    lstm_metrics = json.loads((root / "results" / "lstm_metrics.json").read_text(encoding="utf-8"))
    baseline_path = root / "metrics.json"
    baseline_metrics = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    comparison_df = pd.read_csv(root / "results" / "model_comparison.csv")
    classical_preds = pd.read_csv(root / "results" / "classical_predictions.csv")
    lstm_preds = pd.read_csv(root / "results" / "lstm_predictions.csv")

    return BrandPulseBundle(
        project_root=root,
        vectorizer=vectorizer,
        classical_model=classical_model,
        lstm_model=lstm_model,
        lstm_tokenizer=lstm_tokenizer,
        lstm_config=lstm_config,
        classical_metrics=classical_metrics,
        lstm_metrics=lstm_metrics,
        baseline_metrics=baseline_metrics,
        comparison_df=comparison_df,
        classical_predictions_df=classical_preds,
        lstm_predictions_df=lstm_preds,
    )


def analyze_single_text(text: Any, bundle: BrandPulseBundle) -> dict[str, Any]:
    """Validate single text input and run both saved Classical and LSTM models."""
    if text is None or not isinstance(text, str) or not text.strip():
        return {
            "ok": False,
            "error": "Please enter non-empty text (e.g., a product comment or tweet) to analyze.",
        }

    cleaned = clean_text(text)
    if not cleaned.strip():
        return {
            "ok": False,
            "error": (
                "No alphabetic words remained after removing URLs, @mentions, punctuation, and stop words. "
                "Please enter meaningful text."
            ),
            "cleaned_text": "",
        }

    classical_res = predict_classical([text], bundle.vectorizer, bundle.classical_model)[0]
    max_seq_len = int(bundle.lstm_config.get("max_seq_len", 12))
    lstm_res = predict_lstm([text], bundle.lstm_model, bundle.lstm_tokenizer, max_seq_len=max_seq_len)[0]

    return {
        "ok": True,
        "text": text.strip(),
        "cleaned_text": cleaned,
        "classical": classical_res,
        "lstm": lstm_res,
    }


def analyze_batch_dataframe(
    df: pd.DataFrame,
    bundle: BrandPulseBundle,
    preferred_col: str = "text",
) -> dict[str, Any]:
    """Validate uploaded CSV DataFrame and generate predictions from both saved models."""
    if df is None or df.empty:
        return {"ok": False, "error": "The uploaded CSV file has no rows."}

    if preferred_col in df.columns:
        text_col = preferred_col
    elif len(df.columns) == 1:
        text_col = str(df.columns[0])
    else:
        return {
            "ok": False,
            "error": f"CSV must include a '{preferred_col}' column (found: {list(df.columns)}).",
        }

    raw_series = df[text_col].fillna("").astype(str).tolist()
    cleaned_list = [clean_text(t) for t in raw_series]
    valid_indices = [i for i, c in enumerate(cleaned_list) if c.strip()]
    if not valid_indices:
        return {
            "ok": False,
            "error": "No rows contained analyzable text after preprocessing.",
        }

    valid_texts = [raw_series[i] for i in valid_indices]
    cl_preds = predict_classical(valid_texts, bundle.vectorizer, bundle.classical_model)
    max_seq_len = int(bundle.lstm_config.get("max_seq_len", 12))
    dl_preds = predict_lstm(valid_texts, bundle.lstm_model, bundle.lstm_tokenizer, max_seq_len=max_seq_len)

    rows: list[dict[str, Any]] = []
    valid_map = {idx: pos for pos, idx in enumerate(valid_indices)}
    for row_idx, raw_text in enumerate(raw_series):
        if row_idx not in valid_map:
            rows.append(
                {
                    "row_num": row_idx + 1,
                    "text": raw_text,
                    "cleaned_text": "",
                    "classical_prediction": "invalid/empty",
                    "classical_confidence": 0.0,
                    "lstm_prediction": "invalid/empty",
                    "lstm_confidence": 0.0,
                }
            )
            continue
        pos = valid_map[row_idx]
        c_res = cl_preds[pos]
        d_res = dl_preds[pos]
        rows.append(
            {
                "row_num": row_idx + 1,
                "text": raw_text,
                "cleaned_text": c_res["cleaned_text"],
                "classical_prediction": c_res["predicted_label"],
                "classical_confidence": c_res["confidence"],
                "lstm_prediction": d_res["predicted_label"],
                "lstm_confidence": d_res["confidence"],
            }
        )

    out_df = pd.DataFrame(rows)
    return {
        "ok": True,
        "text_column": text_col,
        "total_rows": len(out_df),
        "valid_rows": len(valid_indices),
        "skipped_rows": len(out_df) - len(valid_indices),
        "results_df": out_df,
    }


def build_simulated_feed(
    bundle: BrandPulseBundle,
    model_choice: str = "TF-IDF + Logistic Regression",
    split_scope: str = "All Synthetic Texts (120)",
    replay_hours: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic simulated 24-hour replay feed from saved synthetic predictions."""
    replay_hours = int(np.clip(replay_hours, 1, 24))
    source_df = (
        bundle.classical_predictions_df.copy()
        if model_choice == "TF-IDF + Logistic Regression"
        else bundle.lstm_predictions_df.copy()
    )

    if split_scope == "Holdout Splits: Validation + Test (48)":
        source_df = source_df[source_df["split"].isin(["validation", "test"])].copy()

    # Deterministic reproducible stream order across splits/groups so hourly replay varies naturally.
    source_df = source_df.sort_values(["split", "group_id", "text_id"]).reset_index(drop=True)
    n_rows = len(source_df)
    stream_order = np.random.default_rng(42).permutation(n_rows)
    source_df = source_df.iloc[stream_order].reset_index(drop=True)
    source_df["sim_hour_offset"] = [int(i * 24 / max(n_rows, 1)) for i in range(n_rows)]

    base_start = datetime(2026, 12, 11, 0, 0)
    source_df["sim_timestamp"] = [
        (base_start + timedelta(hours=int(h), minutes=(idx * 7) % 60)).strftime("%H:%M")
        for idx, h in enumerate(source_df["sim_hour_offset"])
    ]
    source_df["sim_hour_label"] = [f"{int(h):02d}:00" for h in source_df["sim_hour_offset"]]
    source_df["confidence"] = source_df[[f"prob_{c}" for c in CLASS_ORDER]].max(axis=1).round(4)

    active_feed = source_df[source_df["sim_hour_offset"] < replay_hours].copy()

    # Build complete hourly grid up to replay_hours so time-series lines have no gaps.
    hourly_rows: list[dict[str, Any]] = []
    for hr in range(replay_hours):
        hr_df = active_feed[active_feed["sim_hour_offset"] == hr]
        counts = hr_df["predicted_label"].value_counts().to_dict()
        hourly_rows.append(
            {
                "hour_idx": hr,
                "hour_label": f"{hr:02d}:00",
                "positive": int(counts.get("positive", 0)),
                "neutral": int(counts.get("neutral", 0)),
                "negative": int(counts.get("negative", 0)),
                "total": int(len(hr_df)),
            }
        )
    hourly_trend_df = pd.DataFrame(hourly_rows)

    dist_counts = active_feed["predicted_label"].value_counts().to_dict()
    total_active = max(len(active_feed), 1)
    dist_rows = [
        {
            "sentiment": lbl.title(),
            "raw_label": lbl,
            "count": int(dist_counts.get(lbl, 0)),
            "pct": round(100.0 * int(dist_counts.get(lbl, 0)) / total_active, 1),
        }
        for lbl in ("positive", "neutral", "negative")
    ]
    distribution_df = pd.DataFrame(dist_rows)

    return active_feed, hourly_trend_df, distribution_df


def get_evaluation_summary(bundle: BrandPulseBundle) -> dict[str, Any]:
    """Expose saved evaluation metrics, confusion matrices, and LSTM history for display."""
    return {
        "comparison_df": bundle.comparison_df.copy(),
        "classical": bundle.classical_metrics,
        "lstm": bundle.lstm_metrics,
        "baseline": bundle.baseline_metrics,
    }
