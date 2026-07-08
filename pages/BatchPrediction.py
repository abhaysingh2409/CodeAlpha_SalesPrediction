"""Batch prediction page."""

import pandas as pd
import streamlit as st

from utils import FEATURES, build_download_csv, load_artifacts, render_header


def render() -> None:
    model, scaler, _ = load_artifacts()
    render_header("Batch Prediction", "Upload a CSV containing TV, Radio, and Newspaper budgets to score multiple campaigns.")

    sample = pd.DataFrame({"TV": [120.0, 230.0], "Radio": [25.0, 38.0], "Newspaper": [20.0, 45.0]})
    st.download_button(
        "Download Sample Input CSV",
        data=build_download_csv(sample),
        file_name="sample_batch_input.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV with columns: TV, Radio, Newspaper.")
        return

    try:
        batch_df = pd.read_csv(uploaded_file)
        missing = [column for column in FEATURES if column not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
            return

        score_df = batch_df.copy()
        x = score_df[FEATURES].apply(pd.to_numeric, errors="coerce")
        x = x.fillna(x.median(numeric_only=True))
        predictions = model.predict(scaler.transform(x))
        score_df["Predicted Sales"] = predictions

        st.success(f"Generated predictions for {len(score_df):,} rows.")
        st.dataframe(score_df, use_container_width=True)
        st.download_button(
            "Download Prediction Results",
            data=build_download_csv(score_df),
            file_name="batch_sales_predictions.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )
    except Exception as exc:
        st.error(f"Unable to process the uploaded file: {exc}")


if __name__ == "__main__":
    render()
