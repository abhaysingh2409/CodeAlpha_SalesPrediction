"""Marketing analytics page."""

import plotly.express as px
import streamlit as st

from utils import feature_importance_chart, feature_importance_frame, load_dataset, render_header, roi_summary


def render() -> None:
    df = load_dataset()
    render_header("Marketing Analytics", "Translate model output into channel strategy, ROI signals, and budget guidance.")

    importance = feature_importance_frame()
    roi = roi_summary(df)
    strongest = importance.iloc[0]["Feature"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Top Sales Driver", strongest)
    c2.metric("Highest Correlation", roi.iloc[0]["Channel"], f"{roi.iloc[0]['Sales Correlation']:.2f}")
    c3.metric("Avg Sales", f"{df['Sales'].mean():.2f}")

    left, right = st.columns([1.1, 0.9])
    with left:
        st.subheader("Feature Importance")
        st.plotly_chart(feature_importance_chart(), use_container_width=True)

    with right:
        st.subheader("ROI Index")
        st.dataframe(roi, use_container_width=True)
        st.plotly_chart(
            px.bar(roi, x="Channel", y="Estimated ROI Index", color="Channel", title="Estimated ROI by Channel"),
            use_container_width=True,
        )

    st.subheader("AI-Style Marketing Insights")
    st.info(f"{strongest} contributes the most to predicted sales in the selected model.")
    st.success("Recommended allocation: prioritize TV for reach, maintain Radio for response lift, and treat Newspaper as a selective support channel.")
    st.warning("Avoid over-concentrating spend in Newspaper unless campaign objectives require print visibility.")


if __name__ == "__main__":
    render()
