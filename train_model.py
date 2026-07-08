"""Train and persist the sales forecasting model artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Advertising.csv"
MODEL_PATH = BASE_DIR / "advertising_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
REPORT_PATH = BASE_DIR / "model_report.json"
EVALUATION_PATH = BASE_DIR / "evaluation_predictions.csv"

FEATURES = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"
RANDOM_STATE = 42


def load_and_clean_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the advertising dataset and apply reproducible preprocessing."""
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False)]
    df = df.drop_duplicates()

    for column in FEATURES + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df[column] = df[column].fillna(df[column].median())

    return df[FEATURES + [TARGET]]


def evaluate_model(name: str, model, x_test: np.ndarray, y_test: pd.Series) -> dict:
    """Return standard regression metrics for a fitted model."""
    predictions = model.predict(x_test)
    mse = mean_squared_error(y_test, predictions)
    return {
        "model": name,
        "r2_score": float(r2_score(y_test, predictions)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
    }


def train() -> dict:
    """Train candidate models, save the best model, and return the report."""
    df = load_and_clean_data()
    x = df[FEATURES]
    y = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            min_samples_leaf=2,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            random_state=RANDOM_STATE,
        ),
    }

    metrics = []
    fitted_models = {}
    for name, model in candidates.items():
        model.fit(x_train_scaled, y_train)
        fitted_models[name] = model
        metrics.append(evaluate_model(name, model, x_test_scaled, y_test))

    best = max(metrics, key=lambda item: item["r2_score"])
    best_model = fitted_models[best["model"]]
    predictions = best_model.predict(x_test_scaled)
    residuals = y_test.to_numpy() - predictions

    evaluation_df = x_test.copy()
    evaluation_df["Actual Sales"] = y_test.to_numpy()
    evaluation_df["Predicted Sales"] = predictions
    evaluation_df["Residual"] = residuals
    evaluation_df.to_csv(EVALUATION_PATH, index=False)

    report = {
        "features": FEATURES,
        "target": TARGET,
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "random_state": RANDOM_STATE,
        "best_model": best["model"],
        "best_metrics": best,
        "model_comparison": metrics,
        "sales_mean": float(y.mean()),
        "sales_std": float(y.std()),
        "feature_means": {key: float(value) for key, value in x.mean().to_dict().items()},
    }

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    model_report = train()
    print(f"Best model: {model_report['best_model']}")
    print(json.dumps(model_report["best_metrics"], indent=2))
