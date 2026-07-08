"""AI-Powered Sales Forecasting & Marketing Analytics Dashboard."""

from __future__ import annotations

import importlib

import streamlit as st

from utils import LOGO_PATH, add_page_style


PAGES = {
    "Home": "pages.Home",
    "Dataset Explorer": "pages.Dataset",
    "Data Visualization": "pages.Visualization",
    "Sales Prediction": "pages.Prediction",
    "Marketing Analytics": "pages.Analytics",
    "What-If Analysis": "pages.WhatIf",
    "Batch Prediction": "pages.BatchPrediction",
    "Model Performance": "pages.ModelPerformance",
}


def main() -> None:
    st.set_page_config(
        page_title="AI Sales Forecasting Dashboard",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=120)
        st.title("Sales Forecasting")
        st.caption("Marketing mix intelligence")
        theme_choice = st.radio(
            "Theme",
            ["☀️ Light", "🌙 Dark"],
            horizontal=True,
            label_visibility="collapsed",
        )
        selected_page = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        st.divider()
        st.info("Use the sliders, upload files, and charts to test marketing decisions before spending.")

    add_page_style("dark" if "Dark" in theme_choice else "light")
    page_module = importlib.import_module(PAGES[selected_page])
    page_module.render()


if __name__ == "__main__":
    main()
