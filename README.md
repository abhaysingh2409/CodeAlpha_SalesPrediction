# AI-Powered Sales Forecasting & Marketing Analytics Dashboard

A professional Streamlit machine learning dashboard that predicts product sales from advertising budgets and converts model predictions into marketing analytics insights.

## Project Overview

This application uses the classic Advertising dataset to forecast sales based on three marketing channels:

- TV
- Radio
- Newspaper

The dashboard is designed as an end-to-end data science portfolio project. It includes data preprocessing, model comparison, model persistence, interactive visualizations, single prediction, what-if analysis, batch prediction, and business recommendations.

## Features

- Modern Streamlit dashboard with sidebar navigation
- Dataset explorer with shape, schema, missing values, statistics, and correlation matrix
- Interactive Plotly visualizations for distributions, scatter plots, histograms, box plots, and heatmaps
- Machine learning training pipeline with four regression models
- Automatic best model selection using R2 score
- Saved model and scaler with Joblib
- Sales prediction with confidence score and marketing recommendation
- Marketing analytics with feature importance and estimated ROI indicators
- What-if analysis for budget lift scenarios
- Batch CSV prediction with downloadable results
- Model performance page with R2, MAE, MSE, RMSE, residuals, and error distribution

## Machine Learning Workflow

1. Load `Advertising.csv`
2. Remove duplicate rows
3. Drop unnamed index columns
4. Convert feature columns to numeric values
5. Fill missing values with median values
6. Select `TV`, `Radio`, and `Newspaper` as input features
7. Use `Sales` as the prediction target
8. Split data into 80% training and 20% testing with random state 42
9. Scale features with `StandardScaler`
10. Train and compare:
    - Linear Regression
    - Decision Tree Regressor
    - Random Forest Regressor
    - Gradient Boosting Regressor
11. Select the best model by R2 score
12. Save the trained model and scaler with Joblib

## Dataset Description

| Column | Description |
| --- | --- |
| TV | Advertising spend on TV |
| Radio | Advertising spend on Radio |
| Newspaper | Advertising spend on Newspaper |
| Sales | Product sales target |

## Installation

```bash
pip install -r requirements.txt
```

## How to Run

Train the model artifacts:

```bash
python train_model.py
```

Start the Streamlit app:

```bash
streamlit run app.py
```


## Technologies Used

- Python 3.12+
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Matplotlib
- Joblib

