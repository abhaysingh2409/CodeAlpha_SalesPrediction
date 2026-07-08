"""What-if analysis page."""

import plotly.graph_objects as go
import streamlit as st

from utils import load_dataset, make_recommendation, predict_sales, render_header


def render() -> None:
    df = load_dataset()
    render_header("What-If Analysis", "Modify advertising budgets and instantly compare forecasted sales lift.")

    baseline_tv = float(df["TV"].median())
    baseline_radio = float(df["Radio"].median())
    baseline_newspaper = float(df["Newspaper"].median())
    baseline_prediction = predict_sales(baseline_tv, baseline_radio, baseline_newspaper)

    c1, c2, c3 = st.columns(3)
    tv_change = c1.slider("TV Change", -50, 100, 20, 5, format="%d%%")
    radio_change = c2.slider("Radio Change", -50, 100, 10, 5, format="%d%%")
    newspaper_change = c3.slider("Newspaper Change", -50, 100, 0, 5, format="%d%%")

    tv = baseline_tv * (1 + tv_change / 100)
    radio = baseline_radio * (1 + radio_change / 100)
    newspaper = baseline_newspaper * (1 + newspaper_change / 100)
    new_prediction = predict_sales(tv, radio, newspaper)

    sales_change = new_prediction - baseline_prediction
    percent_change = sales_change / max(baseline_prediction, 1) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Baseline Sales", f"{baseline_prediction:.2f}")
    m2.metric("Scenario Sales", f"{new_prediction:.2f}", f"{sales_change:+.2f}")
    m3.metric("Percentage Change", f"{percent_change:+.1f}%")

    fig = go.Figure()
    fig.add_bar(x=["Baseline", "Scenario"], y=[baseline_prediction, new_prediction], marker_color=["#64748b", "#0f766e"])
    fig.update_layout(title="Baseline vs Scenario Forecast", yaxis_title="Predicted Sales", height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.success(make_recommendation(tv, radio, newspaper, new_prediction))


if __name__ == "__main__":
    render()
