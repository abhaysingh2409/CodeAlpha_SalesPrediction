"""Model performance diagnostics page."""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import load_artifacts, load_evaluation_predictions, render_header


def render() -> None:
    _, _, report = load_artifacts()
    evaluation = load_evaluation_predictions()
    render_header("Model Performance", "Review model comparison, forecast accuracy, residuals, and prediction error.")

    best = report["best_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R2 Score", f"{best['r2_score']:.3f}")
    c2.metric("MAE", f"{best['mae']:.3f}")
    c3.metric("MSE", f"{best['mse']:.3f}")
    c4.metric("RMSE", f"{best['rmse']:.3f}")

    st.subheader("Model Comparison")
    comparison = pd.DataFrame(report["model_comparison"]).sort_values("r2_score", ascending=False)
    st.dataframe(comparison, use_container_width=True)
    st.plotly_chart(
        px.bar(comparison, x="model", y="r2_score", color="model", title="R2 Score by Model"),
        use_container_width=True,
    )

    if evaluation.empty:
        st.warning("Evaluation prediction file is missing. Run `python train_model.py` to regenerate diagnostics.")
        return

    left, right = st.columns(2)
    with left:
        scatter = px.scatter(
            evaluation,
            x="Actual Sales",
            y="Predicted Sales",
            title="Actual vs Predicted Sales",
        )
        st.plotly_chart(scatter, use_container_width=True)

    with right:
        residual = px.scatter(
            evaluation,
            x="Predicted Sales",
            y="Residual",
            title="Residual Plot",
            color_discrete_sequence=["#d97706"],
        )
        residual.add_hline(y=0, line_dash="dash", line_color="#334155")
        st.plotly_chart(residual, use_container_width=True)

    st.plotly_chart(
        px.histogram(evaluation, x="Residual", nbins=20, title="Prediction Error Distribution"),
        use_container_width=True,
    )


if __name__ == "__main__":
    render()
