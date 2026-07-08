"""Dataset explorer page."""

import plotly.express as px
import streamlit as st

from utils import load_dataset, render_header


def render() -> None:
    df = load_dataset()
    render_header("Dataset Explorer", "Inspect structure, quality, distributions, and correlations before modeling.")

    st.write("")
    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Shape", f"{df.shape[0]} rows x {df.shape[1]} columns")
    col2.metric("Duplicate Rows", f"{df.duplicated().sum()}")
    col3.metric("Missing Values", f"{int(df.isna().sum().sum())}")

    tab_preview, tab_quality, tab_stats = st.tabs(["Preview", "Quality", "Statistics"])

    with tab_preview:
        st.subheader("Dataset Preview")
        st.dataframe(df, use_container_width=True, height=360)
        st.write("Column Names")
        st.code(", ".join(df.columns), language="text")

    with tab_quality:
        left, right = st.columns(2)
        left.subheader("Data Types")
        left.dataframe(df.dtypes.astype(str).reset_index().rename(columns={"index": "Column", 0: "Type"}))
        right.subheader("Missing Values")
        right.dataframe(df.isna().sum().reset_index().rename(columns={"index": "Column", 0: "Missing"}))

    with tab_stats:
        st.subheader("Summary Statistics")
        st.dataframe(df.describe().T, use_container_width=True)
        st.subheader("Correlation Matrix")
        fig = px.imshow(
            df.corr(numeric_only=True),
            text_auto=".2f",
            color_continuous_scale="Tealrose",
            aspect="auto",
        )
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    render()
