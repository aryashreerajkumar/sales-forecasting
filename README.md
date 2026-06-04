# Sales Forecasting Using Machine Learning

## Project Overview

This project demonstrates forecasting future sales using historical sales data. The goal is to build a simple, beginner-friendly machine learning pipeline that loads time-series sales data, performs exploratory data analysis (EDA), engineers features, trains models (Linear Regression and Random Forest), and evaluates performance.

## Technologies Used

- Python 3.x
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- Jupyter Notebook

## Dataset Description

- File: `data/sales.csv`
- Columns: `Date` (YYYY-MM-DD), `Sales` (numeric)
- The repository includes a sample CSV with monthly sales data.

## Methodology

1. Data Loading & Cleaning: Convert `Date` to datetime, sort, and handle missing values (ffill/bfill).
2. EDA: Display dataset info and summary statistics; visualize sales over time, monthly and yearly patterns.
3. Feature Engineering: Extract `Year`, `Month`, `Day`, `DayOfWeek` and add rolling means (`Sales_MA_3`, `Sales_MA_6`).
4. Modeling: Train a `LinearRegression` model and a `RandomForestRegressor` (optional), evaluate using MAE, MSE, RMSE and R².
5. Visualization: Plot Actual vs Predicted sales and save plots.

## Results

- Model metrics are saved to `screenshots/model_metrics.csv`.
- Example plots are saved under `screenshots/` (e.g., `sales_over_time.png`, `monthly_sales.png`, `actual_vs_predicted.png`).

## Future Enhancements

- Use more advanced time-series models (ARIMA, Prophet, LSTM).
- Add hyperparameter tuning and cross-validation.
- Include external features (promotions, holidays, weather).
- Build a forecasting dashboard.

## Steps to Run the Project

1. Create a Python environment (recommended):

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the script:

```bash
python src/sales_forecasting.py
```

4. Or open the notebook and run cells:

```bash
jupyter notebook notebooks/sales_forecasting.ipynb
```

## Notes for Beginners

- The project is intentionally simple and commented to help first-year students follow the steps.
- The sample dataset is small; replace `data/sales.csv` with your own historical sales data to explore further.
