"""Single prediction page."""

import streamlit as st

from utils import (
    FEATURES,
    build_prediction_report,
    load_artifacts,
    load_dataset,
    make_recommendation,
    predict_sales,
    prediction_confidence,
    render_header,
)


def render() -> None:
    df = load_dataset()
    _, _, report = load_artifacts()
    render_header("Sales Prediction", "Forecast sales for a proposed advertising budget mix.")

    st.write("")
    left, right = st.columns([0.9, 1.1])
    with left:
        tv = st.slider("TV Advertising Budget", 0.0, float(df["TV"].max() * 1.25), float(df["TV"].median()), 1.0)
        radio = st.slider("Radio Advertising Budget", 0.0, float(df["Radio"].max() * 1.25), float(df["Radio"].median()), 0.5)
        newspaper = st.slider(
            "Newspaper Advertising Budget",
            0.0,
            float(df["Newspaper"].max() * 1.25),
            float(df["Newspaper"].median()),
            0.5,
        )
        predict_clicked = st.button("Predict Sales", type="primary", use_container_width=True)

    with right:
        if predict_clicked:
            with st.spinner("Running forecast..."):
                prediction = predict_sales(tv, radio, newspaper)
                confidence, label = prediction_confidence(prediction, report)
                recommendation = make_recommendation(tv, radio, newspaper, prediction)

            m1, m2 = st.columns(2)
            m1.metric("Predicted Sales", f"{prediction:.2f} Units")
            m2.metric("Prediction Confidence", f"{confidence:.1f}%", label)
            st.progress(int(confidence))
            st.success(recommendation)
            st.download_button(
                "Download Prediction Report",
                data=build_prediction_report(
                    dict(zip(FEATURES, [tv, radio, newspaper])),
                    prediction,
                    recommendation,
                ),
                file_name="sales_prediction_report.txt",
                mime="text/plain",
                use_container_width=True,
            )
        else:
            st.info("Set the three budget inputs and click Predict Sales to generate a forecast.")


if __name__ == "__main__":
    render()
