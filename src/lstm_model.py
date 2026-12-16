"""Deep Learning LSTM pipeline and model comparison utilities for BrandPulse AI."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json
from tensorflow.keras.utils import pad_sequences

from src.classical_model import (
    CLASS_ORDER,
    EXCLUDED_COLUMNS,
    FEATURE_COLUMN,
    RANDOM_STATE,
    TARGET_COLUMN,
    evaluate_predictions,
    load_processed_splits,
    plot_confusion_matrix_figure,
)
from src.preprocessing import clean_text

LABEL_TO_ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(CLASS_ORDER)}
ID_TO_LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(CLASS_ORDER)}

OOV_TOKEN = "<UNK>"
DEFAULT_MAX_SEQ_LEN = 12
DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 8
EARLY_STOPPING_PATIENCE = 6


@dataclass(frozen=True)
class LSTMCandidateConfig:
    """Compact LSTM architecture and optimizer hyperparameters tuned strictly on validation."""

    name: str
    embedding_dim: int
    lstm_units: int
    bidirectional: bool
    dropout: float
    learning_rate: float
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    batch_size: int = DEFAULT_BATCH_SIZE
    epochs: int = DEFAULT_EPOCHS
    patience: int = EARLY_STOPPING_PATIENCE


DEFAULT_LSTM_CANDIDATES: tuple[LSTMCandidateConfig, ...] = (
    LSTMCandidateConfig(
        name="lstm_16_lr003",
        embedding_dim=16,
        lstm_units=16,
        bidirectional=False,
        dropout=0.2,
        learning_rate=0.003,
    ),
    LSTMCandidateConfig(
        name="lstm_16_lr005",
        embedding_dim=16,
        lstm_units=16,
        bidirectional=False,
        dropout=0.2,
        learning_rate=0.005,
    ),
    LSTMCandidateConfig(
        name="lstm_8_lr005",
        embedding_dim=16,
        lstm_units=8,
        bidirectional=False,
        dropout=0.2,
        learning_rate=0.005,
    ),
    LSTMCandidateConfig(
        name="bilstm_16_lr003",
        embedding_dim=16,
        lstm_units=16,
        bidirectional=True,
        dropout=0.2,
        learning_rate=0.003,
    ),
)


def fit_train_tokenizer(train_texts: pd.Series | list[str]) -> Tokenizer:
    """Fit a Keras Tokenizer with an <UNK> token strictly on training texts only."""
    tokenizer = Tokenizer(oov_token=OOV_TOKEN, lower=False)
    tokenizer.fit_on_texts(list(train_texts))
    return tokenizer


def encode_and_pad(
    texts: pd.Series | list[str],
    tokenizer: Tokenizer,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> np.ndarray:
    """Convert cleaned texts into integer sequences padded/truncated consistently."""
    sequences = tokenizer.texts_to_sequences(list(texts))
    return pad_sequences(
        sequences,
        maxlen=max_seq_len,
        padding="post",
        truncating="post",
    )


def build_lstm_model(vocab_size: int, config: LSTMCandidateConfig) -> tf.keras.Model:
    """Build Embedding -> LSTM -> Dense(Softmax) TensorFlow/Keras classifier."""
    lstm_layer: tf.keras.layers.Layer = tf.keras.layers.LSTM(
        config.lstm_units,
        dropout=config.dropout,
        name="lstm_encoder",
    )
    if config.bidirectional:
        lstm_layer = tf.keras.layers.Bidirectional(lstm_layer, name="bilstm_encoder")

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(config.max_seq_len,), dtype="int32", name="token_ids"),
            tf.keras.layers.Embedding(
                input_dim=vocab_size,
                output_dim=config.embedding_dim,
                mask_zero=False,
                name="word_embedding",
            ),
            lstm_layer,
            tf.keras.layers.Dense(len(CLASS_ORDER), activation="softmax", name="sentiment_head"),
        ],
        name=f"brandpulse_{config.name}",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _predict_probs(model: tf.keras.Model, sequences: np.ndarray) -> np.ndarray:
    """Run deterministic forward pass without tf.function predict-loop retracing warnings."""
    return model(sequences, training=False).numpy()


def _train_single_candidate(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    vocab_size: int,
    config: LSTMCandidateConfig,
) -> tuple[tf.keras.Model, dict[str, list[float]], dict[str, Any]]:
    """Train one candidate on train split only with validation early stopping."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    model = build_lstm_model(vocab_size=vocab_size, config=config)
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        restore_best_weights=True,
    )
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=[early_stop],
        verbose=0,
    )

    hist_dict = {k: [round(float(v), 6) for v in vals] for k, vals in history.history.items()}
    best_epoch = int(np.argmin(hist_dict["val_loss"])) + 1
    best_val_loss = float(min(hist_dict["val_loss"]))

    val_probs = _predict_probs(model, x_val)
    val_pred_labels = [ID_TO_LABEL[int(i)] for i in np.argmax(val_probs, axis=1)]
    val_true_labels = [ID_TO_LABEL[int(i)] for i in y_val]
    val_metrics = evaluate_predictions(val_true_labels, val_pred_labels)

    summary = {
        **asdict(config),
        "trainable_params": int(model.count_params()),
        "epochs_ran": len(hist_dict["loss"]),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "val_accuracy": val_metrics["accuracy"],
        "val_f1_macro": val_metrics["f1_macro"],
    }
    return model, hist_dict, summary


def select_and_train_lstm_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    candidates: tuple[LSTMCandidateConfig, ...] = DEFAULT_LSTM_CANDIDATES,
) -> tuple[tf.keras.Model, Tokenizer, dict[str, Any], dict[str, list[float]], list[dict[str, Any]]]:
    """Fit tokenizer on train only and select best LSTM candidate on validation."""
    tokenizer = fit_train_tokenizer(train_df[FEATURE_COLUMN])
    vocab_size = len(tokenizer.word_index) + 1

    y_train = train_df[TARGET_COLUMN].map(LABEL_TO_ID).to_numpy(dtype=np.int32)
    y_val = val_df[TARGET_COLUMN].map(LABEL_TO_ID).to_numpy(dtype=np.int32)

    trials: list[dict[str, Any]] = []
    best_bundle: (
        tuple[tuple[float, float, float, int], tf.keras.Model, dict[str, list[float]], dict[str, Any]]
        | None
    ) = None

    for cfg in candidates:
        x_train = encode_and_pad(train_df[FEATURE_COLUMN], tokenizer, cfg.max_seq_len)
        x_val = encode_and_pad(val_df[FEATURE_COLUMN], tokenizer, cfg.max_seq_len)
        model, hist_dict, trial = _train_single_candidate(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            vocab_size=vocab_size,
            config=cfg,
        )
        trials.append(trial)

        # Rank strictly by validation macro-F1, then accuracy, lowest validation loss, fewest params.
        rank_key = (
            trial["val_f1_macro"],
            trial["val_accuracy"],
            -trial["best_val_loss"],
            -trial["trainable_params"],
        )
        if best_bundle is None or rank_key > best_bundle[0]:
            best_bundle = (rank_key, model, hist_dict, trial)

    assert best_bundle is not None
    _, best_model, best_history, best_summary = best_bundle
    return best_model, tokenizer, best_summary, best_history, trials


def plot_training_curves(
    history: dict[str, list[float]],
    best_epoch: int,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Render BrandPulse dark-navy training and validation loss/accuracy curves."""
    epochs = list(range(1, len(history["loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), facecolor="#07101D")

    panels = [
        ("loss", "val_loss", "Loss (Sparse Categorical Crossentropy)", "Loss"),
        ("accuracy", "val_accuracy", "Accuracy Across Epochs", "Accuracy"),
    ]
    for ax, (tr_key, va_key, title, ylabel) in zip(axes, panels):
        ax.set_facecolor("#0F1E34")
        ax.plot(epochs, history[tr_key], color="#2589FF", linewidth=2.2, marker="o", markersize=4, label="Train")
        ax.plot(epochs, history[va_key], color="#14B8A6", linewidth=2.2, marker="o", markersize=4, label="Validation")
        ax.axvline(best_epoch, color="#38BDF8", linestyle="--", linewidth=1.3, alpha=0.85, label=f"Best Epoch ({best_epoch})")
        ax.set_title(title, color="#F8FAFC", fontsize=11, pad=10)
        ax.set_xlabel("Epoch", color="#94A3B8", fontsize=10)
        ax.set_ylabel(ylabel, color="#94A3B8", fontsize=10)
        ax.tick_params(colors="#CBD5E1")
        ax.grid(color="#1E3A5F", linestyle=":", linewidth=0.8, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#1E3A5F")
        legend = ax.legend(facecolor="#0B1628", edgecolor="#1E3A5F", labelcolor="#E2E8F0")
        for txt in legend.get_texts():
            txt.set_color("#E2E8F0")

    fig.suptitle("BrandPulse AI — TensorFlow/Keras LSTM Learning Curves", color="#F8FAFC", fontsize=13, y=1.02)
    plt.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    return fig


def plot_model_comparison_figure(
    comparison_df: pd.DataFrame,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Render grouped bar chart comparing Test metrics across models."""
    test_rows = comparison_df[comparison_df["split"] == "test"].copy()
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    colors = ["#2589FF", "#14B8A6", "#38BDF8"]

    fig, ax = plt.subplots(figsize=(8.8, 4.6), facecolor="#07101D")
    ax.set_facecolor("#0F1E34")

    x = np.arange(len(metrics))
    n_models = len(test_rows)
    width = 0.72 / max(n_models, 1)

    for idx, (_, row) in enumerate(test_rows.iterrows()):
        vals = [float(row[m]) for m in metrics]
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width * 0.9, label=row["model"], color=colors[idx % len(colors)])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.02,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                color="#E2E8F0",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#E2E8F0", fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", color="#94A3B8", fontsize=10)
    ax.set_title("BrandPulse AI — Classical NLP vs. Deep Learning LSTM (Test Split, n=24)", color="#F8FAFC", fontsize=12, pad=12)
    ax.tick_params(colors="#CBD5E1")
    ax.grid(axis="y", color="#1E3A5F", linestyle=":", linewidth=0.8, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E3A5F")
    ax.legend(facecolor="#0B1628", edgecolor="#1E3A5F", labelcolor="#E2E8F0")

    plt.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    return fig


def save_lstm_artifacts(
    model: tf.keras.Model,
    tokenizer: Tokenizer,
    config_payload: dict[str, Any],
    metrics_payload: dict[str, Any],
    predictions_df: pd.DataFrame,
    models_dir: str | Path,
    results_dir: str | Path,
) -> dict[str, str]:
    """Persist Keras LSTM model, JSON tokenizer, config, metrics, predictions, and plots."""
    m_dir = Path(models_dir)
    r_dir = Path(results_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    model_path = m_dir / "lstm_model.keras"
    tok_path = m_dir / "lstm_tokenizer.json"
    cfg_path = m_dir / "lstm_config.json"
    metrics_path = r_dir / "lstm_metrics.json"
    preds_path = r_dir / "lstm_predictions.csv"
    curves_path = r_dir / "lstm_training_curves.png"
    cm_val_path = r_dir / "lstm_confusion_matrix_validation.png"
    cm_test_path = r_dir / "lstm_confusion_matrix_test.png"

    model.save(model_path)
    tok_path.write_text(tokenizer.to_json(), encoding="utf-8")
    cfg_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    predictions_df.to_csv(preds_path, index=False)

    fig_curves = plot_training_curves(
        metrics_payload["training_history"],
        metrics_payload["selected_candidate"]["best_epoch"],
        curves_path,
    )
    plt.close(fig_curves)

    fig_val = plot_confusion_matrix_figure(
        metrics_payload["validation"]["confusion_matrix"],
        CLASS_ORDER,
        "TensorFlow/Keras LSTM — Validation Confusion Matrix",
        cm_val_path,
    )
    plt.close(fig_val)

    fig_test = plot_confusion_matrix_figure(
        metrics_payload["test"]["confusion_matrix"],
        CLASS_ORDER,
        "TensorFlow/Keras LSTM — Test Confusion Matrix",
        cm_test_path,
    )
    plt.close(fig_test)

    return {
        "model": str(model_path),
        "tokenizer": str(tok_path),
        "config": str(cfg_path),
        "metrics": str(metrics_path),
        "predictions": str(preds_path),
        "training_curves": str(curves_path),
        "cm_validation": str(cm_val_path),
        "cm_test": str(cm_test_path),
    }


def load_lstm_artifacts(models_dir: str | Path) -> tuple[tf.keras.Model, Tokenizer, dict[str, Any]]:
    """Reload saved Keras LSTM model, JSON tokenizer, and sequence configuration."""
    m_dir = Path(models_dir)
    model = tf.keras.models.load_model(m_dir / "lstm_model.keras")
    tokenizer = tokenizer_from_json((m_dir / "lstm_tokenizer.json").read_text(encoding="utf-8"))
    config = json.loads((m_dir / "lstm_config.json").read_text(encoding="utf-8"))
    return model, tokenizer, config


def predict_lstm(
    texts: list[str],
    model: tf.keras.Model,
    tokenizer: Tokenizer,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> list[dict[str, Any]]:
    """Preprocess raw inputs, pad token sequences, and return LSTM sentiment predictions."""
    cleaned = [clean_text(t) for t in texts]
    padded = encode_and_pad(cleaned, tokenizer, max_seq_len=max_seq_len)
    probs = _predict_probs(model, padded)
    pred_ids = np.argmax(probs, axis=1)

    results: list[dict[str, Any]] = []
    for raw_t, clean_t, seq_row, pred_id, prob_row in zip(
        texts, cleaned, padded, pred_ids, probs
    ):
        prob_map = {cls: round(float(p), 4) for cls, p in zip(CLASS_ORDER, prob_row)}
        results.append(
            {
                "text": raw_t,
                "cleaned_text": clean_t,
                "token_ids": [int(x) for x in seq_row],
                "predicted_label": ID_TO_LABEL[int(pred_id)],
                "confidence": round(float(np.max(prob_row)), 4),
                "probabilities": prob_map,
            }
        )
    return results


def build_model_comparison(
    classical_metrics_path: str | Path,
    lstm_metrics_path: str | Path,
    results_dir: str | Path,
) -> dict[str, Any]:
    """Compare Phase 3 Classical NLP vs. Phase 4 LSTM on the identical validation and test splits."""
    classical = json.loads(Path(classical_metrics_path).read_text(encoding="utf-8"))
    lstm = json.loads(Path(lstm_metrics_path).read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    for model_label, payload in [
        ("TF-IDF + Logistic Regression", classical),
        ("TensorFlow/Keras LSTM", lstm),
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
    csv_path = r_dir / "model_comparison.csv"
    json_path = r_dir / "model_comparison.json"
    chart_path = r_dir / "model_comparison_chart.png"

    comp_df.to_csv(csv_path, index=False)
    comparison_payload = {
        "splits_compared": ["train", "validation", "test"],
        "class_order": list(CLASS_ORDER),
        "records": rows,
        "test_confusion_matrices": {
            "tfidf_logistic_regression": classical["test"]["confusion_matrix"],
            "tensorflow_lstm": lstm["test"]["confusion_matrix"],
        },
    }
    json_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

    fig_comp = plot_model_comparison_figure(comp_df, chart_path)
    plt.close(fig_comp)

    return {
        "comparison_df": comp_df,
        "comparison_payload": comparison_payload,
        "artifacts": {
            "csv": str(csv_path),
            "json": str(json_path),
            "chart": str(chart_path),
        },
    }


def train_and_evaluate_lstm(
    processed_csv_path: str | Path,
    models_dir: str | Path,
    results_dir: str | Path,
) -> dict[str, Any]:
    """Execute leakage-free LSTM workflow: fit tokenizer on train, select on val, test once."""
    full_df, train_df, val_df, test_df = load_processed_splits(processed_csv_path)

    model, tokenizer, best_cfg, history, trials = select_and_train_lstm_model(train_df, val_df)
    max_seq_len = int(best_cfg["max_seq_len"])

    x_train = encode_and_pad(train_df[FEATURE_COLUMN], tokenizer, max_seq_len)
    x_val = encode_and_pad(val_df[FEATURE_COLUMN], tokenizer, max_seq_len)
    x_test = encode_and_pad(test_df[FEATURE_COLUMN], tokenizer, max_seq_len)
    x_all = encode_and_pad(full_df[FEATURE_COLUMN], tokenizer, max_seq_len)

    train_probs = _predict_probs(model, x_train)
    val_probs = _predict_probs(model, x_val)
    test_probs = _predict_probs(model, x_test)
    all_probs = _predict_probs(model, x_all)

    train_preds = [ID_TO_LABEL[int(i)] for i in np.argmax(train_probs, axis=1)]
    val_preds = [ID_TO_LABEL[int(i)] for i in np.argmax(val_probs, axis=1)]
    test_preds = [ID_TO_LABEL[int(i)] for i in np.argmax(test_probs, axis=1)]
    all_preds = [ID_TO_LABEL[int(i)] for i in np.argmax(all_probs, axis=1)]

    train_metrics = evaluate_predictions(train_df[TARGET_COLUMN], train_preds)
    val_metrics = evaluate_predictions(val_df[TARGET_COLUMN], val_preds)
    test_metrics = evaluate_predictions(test_df[TARGET_COLUMN], test_preds)

    prob_df = pd.DataFrame(all_probs, columns=[f"prob_{c}" for c in CLASS_ORDER])
    predictions_df = pd.concat(
        [
            full_df[["text_id", "group_id", "split", "label", "text", "cleaned_text"]],
            pd.Series(all_preds, name="predicted_label"),
            prob_df,
        ],
        axis=1,
    )

    vocab_size = len(tokenizer.word_index) + 1
    config_payload: dict[str, Any] = {
        "model_name": "TensorFlow/Keras LSTM",
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "random_state": RANDOM_STATE,
        "class_order": list(CLASS_ORDER),
        "label_to_id": LABEL_TO_ID,
        "oov_token": OOV_TOKEN,
        "oov_index": int(tokenizer.word_index[OOV_TOKEN]),
        "tokenizer_fitted_on": "train_only",
        "vocab_size_with_pad": vocab_size,
        "max_seq_len": max_seq_len,
        "padding": "post",
        "truncating": "post",
        "architecture": {
            "embedding_dim": best_cfg["embedding_dim"],
            "mask_zero": False,
            "lstm_units": best_cfg["lstm_units"],
            "bidirectional": best_cfg["bidirectional"],
            "dropout": best_cfg["dropout"],
            "dense_units": len(CLASS_ORDER),
            "dense_activation": "softmax",
            "trainable_params": best_cfg["trainable_params"],
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": best_cfg["learning_rate"],
            "loss": "sparse_categorical_crossentropy",
            "batch_size": best_cfg["batch_size"],
            "max_epochs": best_cfg["epochs"],
            "early_stopping_monitor": "val_loss",
            "early_stopping_patience": best_cfg["patience"],
            "epochs_ran": best_cfg["epochs_ran"],
            "best_epoch": best_cfg["best_epoch"],
        },
    }

    metrics_payload: dict[str, Any] = {
        "model_name": "TensorFlow/Keras LSTM",
        "feature_column": FEATURE_COLUMN,
        "target_column": TARGET_COLUMN,
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "split_sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "config": config_payload,
        "selected_candidate": best_cfg,
        "validation_tuning_trials": trials,
        "training_history": history,
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
    }

    artifact_paths = save_lstm_artifacts(
        model=model,
        tokenizer=tokenizer,
        config_payload=config_payload,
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
