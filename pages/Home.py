"""Home page for the sales forecasting dashboard."""

import streamlit as st

from utils import load_artifacts, load_dataset, render_banner, render_header


def render() -> None:
    df = load_dataset()
    _, _, report = load_artifacts()

    render_banner()
    render_header(
        "AI-Powered Sales Forecasting & Marketing Analytics Dashboard",
        "Predict product sales from TV, Radio, and Newspaper advertising budgets while turning model output into marketing decisions.",
    )

    st.write("")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Features", "3")
    col3.metric("Best Model", report["best_model"])
    col4.metric("R2 Score", f"{report['best_metrics']['r2_score']:.3f}")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Business Objective")
        st.write(
            "Estimate sales from planned advertising spend and identify which marketing channels are most effective. "
            "The dashboard supports individual predictions, batch scoring, what-if planning, model diagnostics, and executive-level recommendations."
        )
        st.subheader("Key Features")
        st.markdown(
            """
            - Data quality checks, summary statistics, and correlation analysis
            - Interactive Plotly visualizations for campaign performance
            - Machine learning model comparison across four regression algorithms
            - Sales prediction with confidence, recommendations, and report download
            - What-if simulation and batch prediction workflow
            """
        )

    with right:
        st.subheader("Dataset Information")
        st.dataframe(df.head(8), use_container_width=True)
        st.info("Inputs: TV, Radio, Newspaper. Target: Sales.")


if __name__ == "__main__":
    render()
