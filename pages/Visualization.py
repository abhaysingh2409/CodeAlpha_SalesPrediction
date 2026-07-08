"""Interactive visualization page."""

import plotly.express as px
import streamlit as st

from utils import feature_importance_chart, load_dataset, render_header


def render() -> None:
    df = load_dataset()
    render_header("Data Visualization", "Explore the relationship between advertising budgets and sales.")

    tab_dist, tab_scatter, tab_compare, tab_importance = st.tabs(
        ["Distributions", "Channel Impact", "Correlations", "Feature Importance"]
    )

    with tab_dist:
        left, right = st.columns(2)
        left.plotly_chart(
            px.histogram(df, x="Sales", nbins=24, title="Sales Distribution", color_discrete_sequence=["#0f766e"]),
            use_container_width=True,
        )
        right.plotly_chart(
            px.box(df, y=["TV", "Radio", "Newspaper", "Sales"], title="Box Plot"),
            use_container_width=True,
        )

    with tab_scatter:
        c1, c2, c3 = st.columns(3)
        c1.plotly_chart(px.scatter(df, x="TV", y="Sales", title="TV vs Sales"), use_container_width=True)
        c2.plotly_chart(px.scatter(df, x="Radio", y="Sales", title="Radio vs Sales"), use_container_width=True)
        c3.plotly_chart(
            px.scatter(df, x="Newspaper", y="Sales", title="Newspaper vs Sales"),
            use_container_width=True,
        )

    with tab_compare:
        channel = st.selectbox("Select advertising channel", ["TV", "Radio", "Newspaper"])
        fig = px.histogram(df, x=channel, y="Sales", histfunc="avg", nbins=20, title=f"Average Sales by {channel} Budget")
        st.plotly_chart(fig, use_container_width=True)

        heatmap = px.imshow(
            df.corr(numeric_only=True),
            text_auto=".2f",
            color_continuous_scale="Tealrose",
            title="Correlation Heatmap",
        )
        st.plotly_chart(heatmap, use_container_width=True)

    with tab_importance:
        st.plotly_chart(feature_importance_chart(), use_container_width=True)
        st.success("Feature importance shows the model's learned contribution of each advertising channel.")


if __name__ == "__main__":
    render()
