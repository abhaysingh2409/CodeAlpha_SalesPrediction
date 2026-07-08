"""Shared helpers for the Streamlit sales forecasting dashboard."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Advertising.csv"
MODEL_PATH = BASE_DIR / "advertising_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
REPORT_PATH = BASE_DIR / "model_report.json"
EVALUATION_PATH = BASE_DIR / "evaluation_predictions.csv"
LOGO_PATH = BASE_DIR / "assets" / "logo.png"
BANNER_PATH = BASE_DIR / "assets" / "banner.png"

FEATURES = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False)]
    df = df.drop_duplicates()
    for column in FEATURES + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df[column] = df[column].fillna(df[column].median())
    return df[FEATURES + [TARGET]]


@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists() or not REPORT_PATH.exists():
        st.error("Model artifacts are missing. Run `python train_model.py` first.")
        st.stop()

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return model, scaler, report


@st.cache_data(show_spinner=False)
def load_evaluation_predictions() -> pd.DataFrame:
    if EVALUATION_PATH.exists():
        return pd.read_csv(EVALUATION_PATH)
    return pd.DataFrame()


def add_page_style(theme: str = "light") -> None:
    is_dark = theme == "dark"
    app_background = (
        """
        radial-gradient(circle at top left, rgba(20, 184, 166, 0.20), transparent 32rem),
        linear-gradient(135deg, #0f172a 0%, #102a43 48%, #231b12 100%)
        """
        if is_dark
        else """
        radial-gradient(circle at top left, rgba(15, 118, 110, 0.14), transparent 32rem),
        linear-gradient(135deg, #f8fafc 0%, #eef6f4 46%, #fff7ed 100%)
        """
    )
    ink = "#f8fafc" if is_dark else "#172033"
    muted = "#cbd5e1" if is_dark else "#637083"
    panel = "rgba(15, 23, 42, 0.72)" if is_dark else "rgba(255, 255, 255, 0.82)"
    hero_panel = "rgba(15, 23, 42, 0.78)" if is_dark else "rgba(255, 255, 255, 0.72)"
    line = "rgba(226, 232, 240, 0.18)" if is_dark else "rgba(23, 32, 51, 0.12)"
    metric_panel = "rgba(15, 23, 42, 0.76)" if is_dark else "rgba(255, 255, 255, 0.76)"

    st.markdown(
        f"""
        <style>
        :root {{
            --ink: {ink};
            --muted: {muted};
            --panel: {panel};
            --line: {line};
            --accent: #0f766e;
            --gold: #d97706;
        }}
        .stApp {{
            background: {app_background};
            color: var(--ink);
        }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0f172a 0%, #134e4a 100%);
        }}
        [data-testid="stSidebar"] * {{
            color: #f8fafc !important;
        }}
        .hero {{
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1.25rem 1.4rem;
            background: {hero_panel};
            box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08);
        }}
        .metric-card {{
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            background: var(--panel);
            min-height: 118px;
        }}
        .small-muted {{
            color: var(--muted);
            font-size: 0.92rem;
        }}
        .section-label {{
            color: #0f766e;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0;
            font-size: 0.78rem;
        }}
        div[data-testid="stMetric"] {{
            background: {metric_panel};
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }}
        h1, h2, h3, h4, h5, h6, p, li, label, span {{
            color: inherit;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_banner() -> None:
    if BANNER_PATH.exists():
        st.image(str(BANNER_PATH), use_container_width=True)


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="section-label">AI sales intelligence</div>
            <h1>{title}</h1>
            <p class="small-muted">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def predict_sales(tv: float, radio: float, newspaper: float) -> float:
    model, scaler, _ = load_artifacts()
    features = pd.DataFrame([[tv, radio, newspaper]], columns=FEATURES)
    scaled = scaler.transform(features)
    return float(model.predict(scaled)[0])


def prediction_confidence(prediction: float, report: dict) -> tuple[float, str]:
    rmse = report["best_metrics"]["rmse"]
    mean_sales = max(report.get("sales_mean", prediction), 1)
    score = max(0.0, min(99.0, 100.0 - (rmse / mean_sales * 100.0)))
    label = "High" if score >= 85 else "Moderate" if score >= 70 else "Conservative"
    return score, label


def make_recommendation(tv: float, radio: float, newspaper: float, prediction: float) -> str:
    total = max(tv + radio + newspaper, 1)
    tv_share = tv / total
    radio_share = radio / total
    newspaper_share = newspaper / total

    if prediction >= 20 and tv_share >= 0.55 and radio_share >= 0.15:
        return "Strong mix. Maintain TV reach and use Radio to amplify campaign recall."
    if tv_share < 0.45:
        return "Increase TV investment; it is usually the strongest sales driver in this dataset."
    if radio_share < 0.12:
        return "Add Radio support to improve conversion efficiency around existing TV spend."
    if newspaper_share > 0.30:
        return "Rebalance some Newspaper budget into TV or Radio for a higher expected sales lift."
    return "Budget mix is balanced. Test a small TV increase and monitor incremental sales."


def feature_importance_frame() -> pd.DataFrame:
    model, _, report = load_artifacts()
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_)
    else:
        values = np.array([0.60, 0.30, 0.10])
    values = values / values.sum()
    frame = pd.DataFrame({"Feature": report["features"], "Importance": values})
    return frame.sort_values("Importance", ascending=False)


def feature_importance_chart() -> go.Figure:
    frame = feature_importance_frame()
    fig = px.bar(
        frame,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Feature",
        color_discrete_map={
            "TV": "#0f766e",
            "Radio": "#2563eb",
            "Newspaper": "#d97706",
        },
        text=frame["Importance"].map(lambda value: f"{value:.1%}"),
    )
    fig.update_layout(showlegend=False, height=360, yaxis={"categoryorder": "total ascending"})
    return fig


def roi_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURES:
        corr = df[[feature, TARGET]].corr().iloc[0, 1]
        efficiency = df[TARGET].sum() / max(df[feature].sum(), 1)
        rows.append(
            {
                "Channel": feature,
                "Sales Correlation": corr,
                "Estimated ROI Index": efficiency,
                "Average Budget": df[feature].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("Sales Correlation", ascending=False)


def build_download_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def build_prediction_report(inputs: dict, prediction: float, recommendation: str) -> bytes:
    buffer = BytesIO()
    lines = [
        "Sales Forecasting Prediction Report",
        "",
        f"TV Budget: {inputs['TV']:.2f}",
        f"Radio Budget: {inputs['Radio']:.2f}",
        f"Newspaper Budget: {inputs['Newspaper']:.2f}",
        f"Predicted Sales: {prediction:.2f}",
        f"Recommendation: {recommendation}",
    ]
    buffer.write("\n".join(lines).encode("utf-8"))
    return buffer.getvalue()
