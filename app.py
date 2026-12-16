"""BrandPulse AI — Streamlit Analytics Console."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.classical_model import CLASS_ORDER
from src.dashboard_service import (
    BrandPulseBundle,
    analyze_batch_dataframe,
    analyze_single_text,
    build_simulated_feed,
    get_evaluation_summary,
    load_model_bundle,
)

PROJECT_ROOT = Path(__file__).resolve().parent
LOGO_PATH = PROJECT_ROOT / "assets" / "brandpulse_logo.png"
ICON_PATH = PROJECT_ROOT / "assets" / "brandpulse_icon.png"

COLOR_POS = "#2589FF"
COLOR_NEU = "#14B8A6"
COLOR_NEG = "#0891B2"
COLOR_CYAN = "#38BDF8"
COLOR_CARD = "#0F1E34"
COLOR_TEXT = "#F1F5F9"
COLOR_MUTED = "#94A3B8"
COLOR_GRID = "rgba(56, 189, 248, 0.12)"

SENTIMENT_COLORS = {
    "positive": COLOR_POS,
    "neutral": COLOR_NEU,
    "negative": COLOR_NEG,
}

SAMPLE_PROBES: tuple[str, ...] = (
    "The service was amazing!",
    "I waited 4 hours just to get a cold burger.",
    "The new update is useful and fast.",
    "The dashboard is broken and keeps crashing.",
    "The new update is not useful.",
)

st.set_page_config(
    page_title="BrandPulse AI - Analytics Console",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else ":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def _image_data_uri(path_str: str) -> str:
    """Encode a local PNG asset as a base64 data URI for responsive HTML rendering."""
    raw = Path(path_str).read_bytes()
    return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"


@st.cache_resource(show_spinner="Loading BrandPulse AI saved models & tokenizers...")
def get_bundle() -> BrandPulseBundle:
    """Load saved TF-IDF + Logistic Regression and TensorFlow/Keras LSTM artifacts once."""
    return load_model_bundle(PROJECT_ROOT)


def inject_console_theme() -> None:
    """Apply dark-navy, rounded blue-card, and subtle cyan-glow styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 18% 0%, #0D1E36 0%, #060E1A 58%, #050B14 100%);
            color: #F1F5F9;
        }
        [data-testid="stHeader"] {
            background: rgba(6, 14, 26, 0.72);
            backdrop-filter: blur(8px);
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #07111F 0%, #060E1A 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.16);
        }
        .block-container {
            padding-top: 3.1rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        /* Sidebar nav pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.45rem 0.75rem;
            margin-bottom: 0.3rem;
            transition: all 0.2s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(37, 137, 255, 0.10);
            border-color: rgba(56, 189, 248, 0.25);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, rgba(37, 137, 255, 0.24) 0%, rgba(20, 184, 166, 0.10) 100%);
            border: 1px solid rgba(56, 189, 248, 0.50);
            box-shadow: 0 0 16px rgba(37, 137, 255, 0.20);
        }
        /* Top console header bar */
        .bp-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.65rem 1rem;
            background: linear-gradient(90deg, rgba(15, 30, 52, 0.94) 0%, rgba(12, 20, 42, 0.94) 100%);
            border: 1px solid rgba(56, 189, 248, 0.32);
            border-radius: 14px;
            padding: 0.75rem 1.2rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 0 26px rgba(14, 165, 233, 0.12), 0 0 18px rgba(139, 92, 246, 0.10);
        }
        .bp-brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            flex: 1 1 360px;
            min-width: 0;
        }
        .bp-header-icon {
            width: 46px;
            height: 46px;
            border-radius: 11px;
            overflow: hidden;
            flex-shrink: 0;
            border: 1px solid rgba(56, 189, 248, 0.45);
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.22), 0 0 12px rgba(139, 92, 246, 0.22);
            background: #02041D;
        }
        .bp-header-icon img {
            width: 100%;
            height: 100%;
            display: block;
            object-fit: contain;
        }
        .bp-sidebar-logo {
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(139, 92, 246, 0.35);
            box-shadow: 0 0 18px rgba(56, 189, 248, 0.14), 0 0 12px rgba(139, 92, 246, 0.14);
            margin-bottom: 0.75rem;
            background: #02041D;
        }
        .bp-sidebar-logo img {
            width: 100%;
            height: auto;
            display: block;
        }
        .bp-title {
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #F8FAFC;
            margin: 0;
        }
        .bp-subtitle {
            font-size: 0.78rem;
            color: #94A3B8;
            margin: 0;
        }
        .bp-mode-pill {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            white-space: nowrap;
            flex-shrink: 0;
            color: #38BDF8;
            background: rgba(14, 165, 233, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 999px;
            padding: 0.32rem 0.85rem;
        }
        /* Styled bordered Streamlit containers as glowing cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(180deg, rgba(15, 30, 52, 0.94) 0%, rgba(10, 21, 38, 0.96) 100%);
            border: 1px solid rgba(56, 189, 248, 0.22) !important;
            border-radius: 14px !important;
            box-shadow: 0 6px 24px rgba(2, 8, 20, 0.45), 0 0 18px rgba(56, 189, 248, 0.06);
            padding: 0.35rem 0.55rem;
        }
        .bp-hero-anchor + div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stVerticalBlock"]:has(.bp-hero-marker) > div[data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid rgba(56, 189, 248, 0.50) !important;
            box-shadow: 0 0 28px rgba(37, 137, 255, 0.18), inset 0 0 18px rgba(56, 189, 248, 0.06) !important;
        }
        .bp-card-title {
            font-size: 1.0rem;
            font-weight: 600;
            color: #F8FAFC;
            margin-bottom: 0.1rem;
        }
        .bp-card-caption {
            font-size: 0.78rem;
            color: #94A3B8;
            min-height: 2.1rem;
            margin-bottom: 0.4rem;
        }
        .bp-kpi-card {
            min-height: 112px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            background: linear-gradient(180deg, rgba(16, 33, 58, 0.95) 0%, rgba(11, 24, 43, 0.95) 100%);
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 0 16px rgba(14, 165, 233, 0.06);
        }
        .bp-kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
        }
        .bp-kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-top: 0.15rem;
        }
        .bp-kpi-sub {
            font-size: 0.75rem;
            color: #38BDF8;
            margin-top: 0.1rem;
        }
        .bp-badge-pos {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(37, 137, 255, 0.20);
            color: #60A5FA;
            border: 1px solid rgba(37, 137, 255, 0.55);
        }
        .bp-badge-neu {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(20, 184, 166, 0.18);
            color: #2DD4BF;
            border: 1px solid rgba(20, 184, 166, 0.50);
        }
        .bp-badge-neg {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(14, 116, 144, 0.28);
            color: #38BDF8;
            border: 1px solid rgba(14, 165, 233, 0.45);
        }
        .stButton > button {
            border-radius: 9px;
            border: 1px solid rgba(56, 189, 248, 0.35);
            background: linear-gradient(180deg, rgba(19, 41, 71, 0.95) 0%, rgba(13, 29, 51, 0.95) 100%);
            color: #E2E8F0;
        }
        .stButton > button:hover {
            border-color: #38BDF8;
            color: #FFFFFF;
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.25);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #2589FF 0%, #0EA5E9 100%);
            border: 1px solid rgba(125, 211, 252, 0.6);
            color: #FFFFFF;
            font-weight: 600;
        }
        /* Wrap multi-column chart rows cleanly on narrower desktop viewports to prevent SVG clipping */
        @media (max-width: 1320px) {
            [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.75rem !important;
            }
            [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                min-width: 280px !important;
                flex: 1 1 280px !important;
                width: auto !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render top BrandPulse AI Analytics Console header banner with approved icon badge."""
    if ICON_PATH.exists():
        icon_html = (
            f'<div class="bp-header-icon">'
            f'<img src="{_image_data_uri(str(ICON_PATH))}" alt="BrandPulse AI Icon" />'
            f"</div>"
        )
    else:
        icon_html = ""

    st.markdown(
        f"""
        <div class="bp-topbar">
            <div class="bp-brand-wrap">
                {icon_html}
                <div>
                    <div class="bp-title">BRANDPULSE AI - ANALYTICS CONSOLE</div>
                    <div class="bp-subtitle">Sentiment Analysis on Social-Media-Style Text · Classical NLP vs. TensorFlow/Keras LSTM</div>
                </div>
            </div>
            <div class="bp-mode-pill">SYNTHETIC REPLAY MODE · NO LIVE X/TWITTER API</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sentiment_badge_html(label: str) -> str:
    """Return styled HTML pill for Positive, Neutral, or Negative sentiment."""
    cls_map = {
        "positive": "bp-badge-pos",
        "neutral": "bp-badge-neu",
        "negative": "bp-badge-neg",
    }
    css_class = cls_map.get(label.lower(), "bp-badge-neu")
    return f'<span class="{css_class}">{label.title()}</span>'


def _apply_dark_plotly_layout(fig: go.Figure, height: int = 290, showlegend: bool = True) -> go.Figure:
    """Apply consistent dark-navy card styling across Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=18, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLOR_TEXT, family="Inter, Segoe UI, sans-serif", size=12),
        showlegend=showlegend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#CBD5E1", size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def make_distribution_bar_fig(dist_df: pd.DataFrame) -> go.Figure:
    """Create vertical bar chart of predicted sentiment counts."""
    colors = [SENTIMENT_COLORS[lbl] for lbl in dist_df["raw_label"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=dist_df["sentiment"],
                y=dist_df["count"],
                marker=dict(color=colors, line=dict(color=COLOR_CYAN, width=0.9)),
                text=dist_df["count"],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color="#F8FAFC", size=12),
                width=0.46,
            )
        ]
    )
    _apply_dark_plotly_layout(fig, height=285, showlegend=False)
    fig.update_layout(margin=dict(l=42, r=14, t=28, b=36))
    max_y = max(int(dist_df["count"].max()), 4)
    fig.update_xaxes(showgrid=False, tickangle=0, tickfont=dict(color="#E2E8F0", size=11))
    fig.update_yaxes(
        gridcolor=COLOR_GRID,
        zeroline=False,
        range=[0, max_y * 1.24],
        tickfont=dict(color="#CBD5E1", size=11),
        title=dict(text="Count", font=dict(color=COLOR_MUTED, size=11)),
    )
    return fig


def make_24h_trend_fig(hourly_df: pd.DataFrame) -> go.Figure:
    """Create smooth spline area trend chart for the simulated 24-hour replay."""
    fig = go.Figure()
    series_specs = [
        ("positive", "Positive", COLOR_POS, "rgba(37, 137, 255, 0.25)"),
        ("neutral", "Neutral", COLOR_NEU, "rgba(20, 184, 166, 0.16)"),
        ("negative", "Negative", COLOR_CYAN, "rgba(8, 145, 178, 0.14)"),
    ]
    for col, name, line_color, fill_color in series_specs:
        y_vals = hourly_df[col].tolist()
        fig.add_trace(
            go.Scatter(
                x=hourly_df["hour_label"],
                y=y_vals,
                name=name,
                mode="lines",
                line=dict(color=line_color, width=2.6, shape="spline", smoothing=1.15),
                fill="tozeroy",
                fillcolor=fill_color,
                hovertemplate=f"{name}: %{{y}} tweets at %{{x}}<extra></extra>",
            )
        )

    # Highlight peak positive & neutral points with glowing rings matching the reference UI
    if not hourly_df.empty:
        pos_peak_idx = int(hourly_df["positive"].idxmax())
        neu_peak_idx = int(hourly_df["neutral"].idxmax())
        fig.add_trace(
            go.Scatter(
                x=[hourly_df.loc[pos_peak_idx, "hour_label"], hourly_df.loc[neu_peak_idx, "hour_label"]],
                y=[hourly_df.loc[pos_peak_idx, "positive"], hourly_df.loc[neu_peak_idx, "neutral"]],
                mode="markers",
                showlegend=False,
                hoverinfo="skip",
                marker=dict(
                    size=11,
                    color=[COLOR_POS, COLOR_NEU],
                    line=dict(color="#E0F2FE", width=2),
                ),
            )
        )

    max_y = max(
        int(hourly_df[["positive", "neutral", "negative"]].to_numpy().max()) if not hourly_df.empty else 3,
        3,
    )
    _apply_dark_plotly_layout(fig, height=285, showlegend=True)
    fig.update_layout(
        margin=dict(l=48, r=14, t=44, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="center", x=0.5, font=dict(color="#E2E8F0", size=11)),
    )
    fig.update_xaxes(showgrid=False, tickfont=dict(color="#CBD5E1", size=11), nticks=6, tickangle=0)
    fig.update_yaxes(
        gridcolor=COLOR_GRID,
        zeroline=False,
        range=[0, max_y + 0.75],
        dtick=1,
        tickfont=dict(color="#CBD5E1", size=11),
        title=dict(text="Tweets / Hour", font=dict(color=COLOR_MUTED, size=11)),
    )
    return fig


def make_distribution_pie_fig(dist_df: pd.DataFrame) -> go.Figure:
    """Create sentiment share donut/pie chart showing % Positive, Neutral, Negative."""
    colors = [SENTIMENT_COLORS[lbl] for lbl in dist_df["raw_label"]]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=dist_df["sentiment"],
                values=dist_df["count"],
                hole=0.45,
                sort=False,
                marker=dict(colors=colors, line=dict(color="#07101D", width=2)),
                textinfo="percent",
                textposition="inside",
                insidetextorientation="horizontal",
                textfont=dict(color="#F8FAFC", size=12),
                hovertemplate="%{label}: %{value} tweets (%{percent})<extra></extra>",
            )
        ]
    )
    _apply_dark_plotly_layout(fig, height=285, showlegend=True)
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.06,
            xanchor="center",
            x=0.5,
            font=dict(color="#E2E8F0", size=11),
        ),
        margin=dict(l=10, r=10, t=16, b=46),
    )
    return fig


def make_probability_bar_fig(prob_map: dict[str, float], title: str) -> go.Figure:
    """Create horizontal probability bar chart for single-text inference."""
    ordered = ["positive", "neutral", "negative"]
    vals = [round(100.0 * float(prob_map.get(lbl, 0.0)), 1) for lbl in ordered]
    colors = [SENTIMENT_COLORS[lbl] for lbl in ordered]
    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=[lbl.title() for lbl in ordered],
                orientation="h",
                marker=dict(color=colors, line=dict(color=COLOR_CYAN, width=0.8)),
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color="#F8FAFC", size=11),
            )
        ]
    )
    _apply_dark_plotly_layout(fig, height=195, showlegend=False)
    fig.update_layout(
        title=dict(text=title, font=dict(color="#E2E8F0", size=12), x=0),
        margin=dict(l=68, r=44, t=34, b=24),
    )
    fig.update_xaxes(range=[0, 118], gridcolor=COLOR_GRID, ticksuffix="%", tickfont=dict(color="#CBD5E1", size=10))
    fig.update_yaxes(showgrid=False, tickfont=dict(color="#E2E8F0", size=11))
    return fig


def make_confusion_matrix_plotly(cm: list[list[int]], title: str) -> go.Figure:
    """Render an interactive dark-navy confusion matrix heatmap with high-contrast cell values."""
    z = np.asarray(cm, dtype=int)
    max_val = max(int(z.max()), 1)
    labels = [lbl.title() for lbl in CLASS_ORDER]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            zmin=0,
            zmax=max_val,
            xgap=4,
            ygap=4,
            colorscale=[
                [0.0, "#11243E"],
                [0.25, "#15436B"],
                [0.55, "#0E7490"],
                [0.8, "#2589FF"],
                [1.0, "#38BDF8"],
            ],
            colorbar=dict(
                title=dict(text="Count", font=dict(color="#CBD5E1", size=11)),
                tickfont=dict(color="#CBD5E1", size=11),
                dtick=max(1, max_val // 4),
                thickness=14,
                len=0.88,
            ),
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )

    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            val = int(z[i, j])
            norm = val / max_val
            # Dark navy ink on bright cyan/blue tiles; crisp light text on dark & zero tiles
            if norm >= 0.65:
                txt_color = "#04101F"
            elif val == 0:
                txt_color = "#CBD5E1"
            else:
                txt_color = "#F8FAFC"

            fig.add_annotation(
                x=labels[j],
                y=labels[i],
                text=f"<b>{val}</b>",
                showarrow=False,
                font=dict(color=txt_color, size=16, family="Inter, Segoe UI, sans-serif"),
            )

    _apply_dark_plotly_layout(fig, height=355, showlegend=False)
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F8FAFC", size=13), x=0.0, y=0.96),
        margin=dict(l=84, r=36, t=54, b=60),
    )
    fig.update_xaxes(
        title=dict(text="Predicted Sentiment", font=dict(color="#CBD5E1", size=12), standoff=10),
        tickfont=dict(color="#F1F5F9", size=12),
        side="bottom",
        showgrid=False,
    )
    fig.update_yaxes(
        title=dict(text="True Sentiment", font=dict(color="#CBD5E1", size=12), standoff=10),
        tickfont=dict(color="#F1F5F9", size=12),
        autorange="reversed",
        showgrid=False,
    )
    return fig


def make_comparison_bar_fig(comp_df: pd.DataFrame) -> go.Figure:
    """Create grouped bar chart comparing Test metrics from saved model_comparison.csv."""
    test_df = comp_df[comp_df["split"] == "test"]
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision_macro", "Macro Precision"),
        ("recall_macro", "Macro Recall"),
        ("f1_macro", "Macro F1"),
    ]
    fig = go.Figure()
    model_colors = {
        "TF-IDF + Logistic Regression": COLOR_POS,
        "TensorFlow/Keras LSTM": COLOR_NEU,
    }
    for _, row in test_df.iterrows():
        model_name = str(row["model"])
        vals = [float(row[k]) for k, _ in metrics]
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=[lbl for _, lbl in metrics],
                y=vals,
                marker=dict(color=model_colors.get(model_name, COLOR_CYAN), line=dict(color=COLOR_CYAN, width=0.6)),
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color="#F8FAFC", size=11),
            )
        )
    _apply_dark_plotly_layout(fig, height=345, showlegend=True)
    fig.update_layout(
        barmode="group",
        bargap=0.28,
        bargroupgap=0.14,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="center", x=0.5, font=dict(color="#E2E8F0", size=11)),
        margin=dict(l=46, r=16, t=44, b=36),
    )
    fig.update_xaxes(showgrid=False, tickangle=0, tickfont=dict(color="#E2E8F0", size=11))
    fig.update_yaxes(range=[0, 1.16], gridcolor=COLOR_GRID, tickfont=dict(color="#CBD5E1", size=11))
    return fig


def make_lstm_curves_fig(history: dict[str, list[float]], best_epoch: int, metric_pair: tuple[str, str], ylabel: str) -> go.Figure:
    """Plot saved LSTM train vs validation curve across epochs without title/legend overlap."""
    tr_key, va_key = metric_pair
    epochs = list(range(1, len(history[tr_key]) + 1))
    max_y = max(max(history[tr_key]), max(history[va_key]))
    y_upper = 1.12 if tr_key == "accuracy" else round(max_y * 1.15, 2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history[tr_key],
            name="Train",
            mode="lines+markers",
            line=dict(color=COLOR_POS, width=2.4),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history[va_key],
            name="Validation",
            mode="lines+markers",
            line=dict(color=COLOR_NEU, width=2.4),
            marker=dict(size=6),
        )
    )
    fig.add_vline(
        x=best_epoch,
        line_dash="dash",
        line_color=COLOR_CYAN,
        line_width=1.6,
    )
    fig.add_annotation(
        x=best_epoch,
        y=y_upper * 0.92 if tr_key == "loss" else 0.14,
        xshift=-48 if tr_key == "loss" else 48,
        text=f"Best Epoch {best_epoch}",
        showarrow=False,
        font=dict(color=COLOR_CYAN, size=11),
        bgcolor="rgba(10, 21, 38, 0.85)",
        bordercolor="rgba(56, 189, 248, 0.45)",
        borderpad=4,
    )
    _apply_dark_plotly_layout(fig, height=300, showlegend=True)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(color="#E2E8F0", size=11)),
        margin=dict(l=48, r=16, t=38, b=42),
    )
    fig.update_xaxes(
        title=dict(text="Epoch", font=dict(color="#CBD5E1", size=11)),
        dtick=2,
        tickfont=dict(color="#CBD5E1", size=11),
        gridcolor=COLOR_GRID,
    )
    fig.update_yaxes(
        title=dict(text=ylabel, font=dict(color="#CBD5E1", size=11)),
        range=[0, y_upper],
        gridcolor=COLOR_GRID,
        tickfont=dict(color="#CBD5E1", size=11),
    )
    return fig


def render_overview_page(
    bundle: BrandPulseBundle,
    model_choice: str,
    split_scope: str,
    replay_hours: int,
) -> None:
    """Render the main BrandPulse Analytics Console matching the reference layout."""
    feed_df, hourly_df, dist_df = build_simulated_feed(
        bundle,
        model_choice=model_choice,
        split_scope=split_scope,
        replay_hours=replay_hours,
    )

    total_n = int(len(feed_df))
    pct_lookup = {row["raw_label"]: row["pct"] for _, row in dist_df.iterrows()}
    cnt_lookup = {row["raw_label"]: row["count"] for _, row in dist_df.iterrows()}

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (k1, "Replayed Synthetic Texts", f"{total_n}", f"Window: 00:00 – {replay_hours - 1:02d}:59 (Simulated)"),
        (k2, "Predicted Positive", f"{pct_lookup['positive']:.1f}%", f"{cnt_lookup['positive']} texts ({model_choice})"),
        (k3, "Predicted Neutral", f"{pct_lookup['neutral']:.1f}%", f"{cnt_lookup['neutral']} texts"),
        (k4, "Predicted Negative", f"{pct_lookup['negative']:.1f}%", f"{cnt_lookup['negative']} texts"),
    ]
    for col, label, val, sub in kpis:
        with col:
            st.markdown(
                f"""
                <div class="bp-kpi-card">
                    <div class="bp-kpi-label">{label}</div>
                    <div class="bp-kpi-value">{val}</div>
                    <div class="bp-kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Top row: Bar distribution | Highlighted 24-hour Trend Hero Card | Pie share
    c_left, c_mid, c_right = st.columns([1.05, 1.85, 1.05], gap="medium")

    with c_left:
        with st.container(border=True):
            st.markdown('<div class="bp-card-title">Sentiment Analysis</div>', unsafe_allow_html=True)
            st.markdown('<div class="bp-card-caption">Predicted counts across replayed synthetic texts</div>', unsafe_allow_html=True)
            st.plotly_chart(make_distribution_bar_fig(dist_df), width="stretch", theme=None, config={"displayModeBar": False})

    with c_mid:
        st.markdown('<div class="bp-hero-anchor"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="bp-card-title">24-Hour Sentiment Trend (Simulated Replay)</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="bp-card-caption">Hourly synthetic replay · {model_choice}</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(make_24h_trend_fig(hourly_df), width="stretch", theme=None, config={"displayModeBar": False})

    with c_right:
        with st.container(border=True):
            st.markdown('<div class="bp-card-title">Sentiment Distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="bp-card-caption">Share (%) of Positive, Neutral & Negative predictions</div>', unsafe_allow_html=True)
            st.plotly_chart(make_distribution_pie_fig(dist_df), width="stretch", theme=None, config={"displayModeBar": False})

    st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)

    # Bottom row: Simulated Incoming Tweet Feed | Quick Text Check
    b_left, b_right = st.columns([1.75, 1.05], gap="medium")

    with b_left:
        with st.container(border=True):
            st.markdown('<div class="bp-card-title">Simulated Incoming Tweet Feed (Synthetic Replay)</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="bp-card-caption">Replaying records from data/texts.csv with saved model outputs (not live X/Twitter data)</div>',
                unsafe_allow_html=True,
            )
            display_feed = feed_df[
                ["sim_timestamp", "text_id", "split", "text", "cleaned_text", "label", "predicted_label", "confidence"]
            ].rename(
                columns={
                    "sim_timestamp": "Sim Time",
                    "text_id": "ID",
                    "split": "Split",
                    "text": "Original Text (Synthetic)",
                    "cleaned_text": "Cleaned Text",
                    "label": "True Label",
                    "predicted_label": "Predicted",
                    "confidence": "Confidence",
                }
            )
            st.dataframe(display_feed.iloc[::-1].reset_index(drop=True), width="stretch", height=270, hide_index=True)

    with b_right:
        with st.container(border=True):
            st.markdown('<div class="bp-card-title">Quick Prediction Preview</div>', unsafe_allow_html=True)
            st.markdown('<div class="bp-card-caption">Test saved models on new text (for CSV batch upload open Analyze Text & CSV)</div>', unsafe_allow_html=True)
            quick_txt = st.text_input(
                "Enter tweet or customer comment",
                value="The new update is useful and fast.",
                key="overview_quick_input",
            )
            if st.button("Predict Sentiment", type="primary", width="stretch", key="overview_predict_btn"):
                res = analyze_single_text(quick_txt, bundle)
                if not res["ok"]:
                    st.warning(res["error"])
                else:
                    chosen = res["classical"] if model_choice == "TF-IDF + Logistic Regression" else res["lstm"]
                    st.markdown(
                        f"**{model_choice}:** {sentiment_badge_html(chosen['predicted_label'])} &nbsp; Confidence: `{chosen['confidence']:.2%}`",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Preprocessed: `{res['cleaned_text']}`")
                    st.plotly_chart(
                        make_probability_bar_fig(chosen["probabilities"], "Class Probabilities"),
                        width="stretch",
                        theme=None,
                        config={"displayModeBar": False},
                    )


def _set_analyze_text(text: str) -> None:
    """Callback to populate the single-text analyzer input safely."""
    st.session_state["analyze_text_value"] = text


def _reset_replay_hours() -> None:
    """Callback to reset simulated replay window to 24 hours."""
    st.session_state["replay_slider"] = 24


def _advance_replay_hours() -> None:
    """Callback to step the simulated replay window forward by 4 hours."""
    current = int(st.session_state.get("replay_slider", 24))
    st.session_state["replay_slider"] = 4 if current >= 24 else min(24, current + 4)


def render_analyze_page(bundle: BrandPulseBundle) -> None:
    """Render single-text inference and CSV batch prediction view."""
    with st.container(border=True):
        st.markdown('<div class="bp-card-title">Interactive Sentiment Inference (Both Saved Models)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="bp-card-caption">Runs the Phase 2 preprocessing pipeline and saved TF-IDF + Logistic Regression & TensorFlow/Keras LSTM models without retraining</div>',
            unsafe_allow_html=True,
        )

        if "analyze_text_value" not in st.session_state:
            st.session_state["analyze_text_value"] = SAMPLE_PROBES[0]

        st.caption("Quick test inputs (including official Persevex PDF examples):")
        btn_cols = st.columns(len(SAMPLE_PROBES))
        for idx, (col, sample_txt) in enumerate(zip(btn_cols, SAMPLE_PROBES)):
            with col:
                short_lbl = sample_txt if len(sample_txt) <= 26 else sample_txt[:23] + "..."
                st.button(
                    short_lbl,
                    key=f"probe_btn_{idx}",
                    width="stretch",
                    on_click=_set_analyze_text,
                    args=(sample_txt,),
                )

        user_text = st.text_area(
            "Input text to classify",
            key="analyze_text_value",
            height=90,
            placeholder="Type a tweet or customer review...",
        )

        if st.button("Analyze Text", type="primary", key="run_single_analyze"):
            pass

        result = analyze_single_text(user_text, bundle)
        if not result["ok"]:
            st.warning(result["error"])
        else:
            st.info(f"**Preprocessed Text (`cleaned_text`):** `{result['cleaned_text']}`")
            col_cl, col_dl = st.columns(2, gap="medium")

            with col_cl:
                cl = result["classical"]
                with st.container(border=True):
                    st.markdown(
                        f'<div class="bp-card-title">TF-IDF + Logistic Regression</div>'
                        f'<p style="margin:0.4rem 0;">Prediction: {sentiment_badge_html(cl["predicted_label"])} '
                        f'&nbsp;|&nbsp; Confidence: <strong>{cl["confidence"]:.2%}</strong></p>',
                        unsafe_allow_html=True,
                    )
                    st.plotly_chart(
                        make_probability_bar_fig(cl["probabilities"], "Classical Probability Distribution"),
                        width="stretch",
                        theme=None,
                        config={"displayModeBar": False},
                    )

            with col_dl:
                dl = result["lstm"]
                with st.container(border=True):
                    st.markdown(
                        f'<div class="bp-card-title">TensorFlow/Keras LSTM</div>'
                        f'<p style="margin:0.4rem 0;">Prediction: {sentiment_badge_html(dl["predicted_label"])} '
                        f'&nbsp;|&nbsp; Confidence: <strong>{dl["confidence"]:.2%}</strong></p>',
                        unsafe_allow_html=True,
                    )
                    st.plotly_chart(
                        make_probability_bar_fig(dl["probabilities"], "LSTM Probability Distribution"),
                        width="stretch",
                        theme=None,
                        config={"displayModeBar": False},
                    )
                    st.caption(f"Padded Token IDs (`max_len={bundle.lstm_config['max_seq_len']}`, `<UNK>=1`): `{dl['token_ids']}`")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="bp-card-title">Batch CSV Prediction</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="bp-card-caption">Upload a CSV with a `text` column (or single column) to score with both saved models locally</div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader("Upload CSV file", type=["csv"], key="batch_csv_upload")
        if uploaded is not None:
            try:
                raw_df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Could not read uploaded CSV file: {exc}")
                return

            batch_res = analyze_batch_dataframe(raw_df, bundle)
            if not batch_res["ok"]:
                st.warning(batch_res["error"])
            else:
                res_df = batch_res["results_df"]
                st.success(
                    f"Processed {batch_res['valid_rows']} valid row(s) from `{batch_res['text_column']}` "
                    f"(skipped {batch_res['skipped_rows']} empty/noise-only row(s))."
                )
                st.dataframe(res_df, width="stretch", hide_index=True)
                st.download_button(
                    label="Download Predictions CSV",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="brandpulse_batch_predictions.csv",
                    mime="text/csv",
                )


def render_comparison_page(bundle: BrandPulseBundle) -> None:
    """Render saved Performance Report comparing Classical vs. LSTM + confusion matrices."""
    summary = get_evaluation_summary(bundle)
    comp_df = summary["comparison_df"]
    classical = summary["classical"]
    lstm = summary["lstm"]
    baseline = summary["baseline"]

    with st.container(border=True):
        st.markdown('<div class="bp-card-title">Dataset Summary (Synthetic Corpus)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="bp-card-caption">Evaluation splits from data/texts.csv — synthetic sample texts using the preserved group-isolated split, not live Twitter/X data.</div>',
            unsafe_allow_html=True,
        )
        ds_cols = st.columns(4, gap="medium")
        ds_cards = [
            (ds_cols[0], "Total dataset", "120 synthetic texts", "Balanced classes (not live Twitter/X)", "clamp(1.02rem, 1.3vw, 1.24rem)"),
            (ds_cols[1], "Training samples", "72", "Preserved train split (60%)", "1.45rem"),
            (ds_cols[2], "Validation samples", "24", "Preserved validation split (20%)", "1.45rem"),
            (ds_cols[3], "Test samples", "24", "Preserved test split (20%)", "1.45rem"),
        ]
        for col, ds_label, ds_val, ds_sub, val_size in ds_cards:
            with col:
                st.markdown(
                    f"""
                    <div class="bp-kpi-card">
                        <div class="bp-kpi-label">{ds_label}</div>
                        <div class="bp-kpi-value" style="font-size: {val_size}; line-height: 1.25;">{ds_val}</div>
                        <div class="bp-kpi-sub">{ds_sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="bp-card-title">Classical NLP vs. Deep Learning Performance Report</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="bp-card-caption">Actual saved metrics from results/model_comparison.csv across the preserved 72 / 24 / 24 splits</div>',
            unsafe_allow_html=True,
        )

        styled_df = comp_df.rename(
            columns={
                "model": "Model",
                "split": "Split",
                "n": "N",
                "accuracy": "Accuracy",
                "precision_macro": "Macro Precision",
                "recall_macro": "Macro Recall",
                "f1_macro": "Macro F1",
            }
        )
        st.dataframe(
            styled_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                "Macro Precision": st.column_config.NumberColumn(format="%.4f"),
                "Macro Recall": st.column_config.NumberColumn(format="%.4f"),
                "Macro F1": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        if baseline:
            val_b = baseline.get("validation", {}).get("macro_f1")
            test_b = baseline.get("test", {}).get("macro_f1")
            st.caption(
                f"Starter Keyword Baseline (`baseline.py`, non-ML lexicon tailored to starter wording): "
                f"Validation Macro F1 = `{val_b}`, Test Macro F1 = `{test_b}`."
            )
        st.plotly_chart(make_comparison_bar_fig(comp_df), width="stretch", theme=None, config={"displayModeBar": False})

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="bp-card-title">Confusion Matrices (Classical vs. LSTM)</div>', unsafe_allow_html=True)
        eval_split = st.radio(
            "Evaluation Split",
            options=["test", "validation"],
            format_func=lambda s: f"{s.title()} Split (n = 24)",
            horizontal=True,
            key="cm_split_radio",
        )
        cm_left, cm_right = st.columns(2, gap="medium")
        with cm_left:
            st.plotly_chart(
                make_confusion_matrix_plotly(
                    classical[eval_split]["confusion_matrix"],
                    f"TF-IDF + Logistic Regression ({eval_split.title()})",
                ),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
        with cm_right:
            st.plotly_chart(
                make_confusion_matrix_plotly(
                    lstm[eval_split]["confusion_matrix"],
                    f"TensorFlow/Keras LSTM ({eval_split.title()})",
                ),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="bp-card-title">LSTM Training & Validation Curves</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="bp-card-caption">EarlyStopping monitored val_loss (patience=6), restoring best epoch 7 of 13</div>',
            unsafe_allow_html=True,
        )
        t1, t2 = st.columns(2, gap="medium")
        best_ep = int(lstm["selected_candidate"]["best_epoch"])
        with t1:
            st.markdown('<div style="font-size:0.9rem; font-weight:600; color:#E2E8F0; margin-bottom:0.2rem;">Loss Curve</div>', unsafe_allow_html=True)
            st.plotly_chart(
                make_lstm_curves_fig(lstm["training_history"], best_ep, ("loss", "val_loss"), "Loss"),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
        with t2:
            st.markdown('<div style="font-size:0.9rem; font-weight:600; color:#E2E8F0; margin-bottom:0.2rem;">Accuracy Curve</div>', unsafe_allow_html=True)
            st.plotly_chart(
                make_lstm_curves_fig(lstm["training_history"], best_ep, ("accuracy", "val_accuracy"), "Accuracy"),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="bp-card-title">Empirical Findings & Dataset Limits</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Classical outperformed LSTM on this small corpus:** Both achieved `0.5000` Test Accuracy (`12/24`), while **TF-IDF + Logistic Regression** led on Test Macro F1 (**`0.4987`** vs. **`0.4127`**) and Test Macro Precision (**`0.6000`** vs. **`0.4667`**).
            - **Why:** Disjoint `group_id` templates introduce unseen vocabulary in validation and test splits (`billing`, `search`, `export`, `helpful`, `irrelevant`, `slow`). Unseen tokens map to `<UNK>` in LSTM, collapsing all `8` neutral test texts into `negative` (`neutral F1 = 0.0000`), whereas TF-IDF retains partial `neutral` separation (`neutral F1 = 0.3077`).
            - **Scope Notice:** Per `README.md`, the 120 synthetic texts (`72 / 24 / 24`) demonstrate pipeline mechanics rather than large-scale Twitter training.
            """
        )


def main() -> None:
    """Entry point for the BrandPulse AI Streamlit Analytics Console."""
    inject_console_theme()
    bundle = get_bundle()

    with st.sidebar:
        if LOGO_PATH.exists():
            st.markdown(
                f'<div class="bp-sidebar-logo">'
                f'<img src="{_image_data_uri(str(LOGO_PATH))}" alt="BrandPulse AI Logo" />'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="padding: 0.4rem 0 0.8rem 0;">
                    <div style="font-size:1.05rem; font-weight:700; color:#F8FAFC; letter-spacing:0.04em;">BRANDPULSE AI</div>
                    <div style="font-size:0.75rem; color:#38BDF8;">NLP Sentiment Analytics</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        page = st.radio(
            "Navigation",
            options=["Overview", "Analyze Text & CSV", "Model Comparison"],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div style="font-size:0.82rem; font-weight:600; color:#CBD5E1; margin-bottom:0.35rem;">Simulated Feed Controls</div>', unsafe_allow_html=True)
        model_choice = st.selectbox(
            "Saved Model for Replay",
            options=["TF-IDF + Logistic Regression", "TensorFlow/Keras LSTM"],
            index=0,
        )
        split_scope = st.selectbox(
            "Synthetic Replay Scope",
            options=["All Synthetic Texts (120)", "Holdout Splits: Validation + Test (48)"],
            index=0,
        )
        if "replay_slider" not in st.session_state:
            st.session_state["replay_slider"] = 24

        replay_hours = st.slider(
            "24-Hour Replay Window",
            min_value=1,
            max_value=24,
            key="replay_slider",
        )

        b1, b2 = st.columns(2)
        with b1:
            st.button("Reset 24h", width="stretch", on_click=_reset_replay_hours)
        with b2:
            st.button("Next +4h", width="stretch", on_click=_advance_replay_hours)

        st.divider()
        st.caption("Data: 120 synthetic texts (`72 train / 24 val / 24 test`). Simulated replay only — no live Twitter/X stream.")

    render_header()

    if page == "Overview":
        render_overview_page(bundle, model_choice=model_choice, split_scope=split_scope, replay_hours=replay_hours)
    elif page == "Analyze Text & CSV":
        render_analyze_page(bundle)
    else:
        render_comparison_page(bundle)


if __name__ == "__main__":
    main()
