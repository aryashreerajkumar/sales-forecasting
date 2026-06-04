"""
Sales Forecasting Using Machine Learning
This script loads a CSV dataset (Date, Sales), performs EDA, feature engineering,
trains a Linear Regression model (optional Random Forest), evaluates and plots results.

Usage:
    python src/sales_forecasting.py

Outputs:
    - Saves plots under `screenshots/`

Author: Generated for beginner-friendly project
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "sales.csv"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
SCREENSHOTS_DIR.mkdir(exist_ok=True)

def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Ensure Date is datetime
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    # Handle missing Sales values by forward-fill then back-fill
    if df['Sales'].isnull().any():
        df['Sales'] = df['Sales'].fillna(method='ffill').fillna(method='bfill')
    # Feature engineering
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    # Rolling features (optional)
    df['Sales_MA_3'] = df['Sales'].rolling(window=3, min_periods=1).mean()
    df['Sales_MA_6'] = df['Sales'].rolling(window=6, min_periods=1).mean()
    return df

def exploratory_data_analysis(df: pd.DataFrame):
    print("\nDataset info:")
    print(df.info())
    print("\nSummary statistics:")
    print(df.describe())

    # Plot sales over time
    plt.figure(figsize=(10,5))
    sns.lineplot(x='Date', y='Sales', data=df, marker='o')
    plt.title('Sales Over Time')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / 'sales_over_time.png')
    plt.close()

    # Monthly pattern
    monthly = df.set_index('Date').resample('M').sum()
    plt.figure(figsize=(10,5))
    sns.lineplot(x=monthly.index, y='Sales', marker='o')
    plt.title('Monthly Sales')
    plt.xlabel('Month')
    plt.ylabel('Sales')
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / 'monthly_sales.png')
    plt.close()

    # Yearly pattern
    yearly = df.groupby('Year')['Sales'].sum().reset_index()
    plt.figure(figsize=(8,4))
    sns.barplot(x='Year', y='Sales', data=yearly, palette='Blues')
    plt.title('Yearly Sales')
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / 'yearly_sales.png')
    plt.close()

def prepare_features(df: pd.DataFrame):
    features = ['Year','Month','Day','DayOfWeek','Sales_MA_3','Sales_MA_6']
    X = df[features].values
    y = df['Sales'].values
    return X, y

def train_and_evaluate(X, y, use_random_forest=False):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    results = {}
    results['LinearRegression'] = evaluate_model(y_test, y_pred_lr, 'linear')

    # Optional Random Forest
    if use_random_forest:
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_test)
        results['RandomForest'] = evaluate_model(y_test, y_pred_rf, 'rf')

    return results, y_test, y_pred_lr

def evaluate_model(y_true, y_pred, tag):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"\nModel ({tag}) Evaluation:")
    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.4f}")
    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2}

def plot_actual_vs_predicted(dates, y_true, y_pred, filename='actual_vs_predicted.png'):
    plt.figure(figsize=(10,5))
    plt.plot(dates, y_true, marker='o', label='Actual')
    plt.plot(dates, y_pred, marker='x', label='Predicted')
    plt.title('Actual vs Predicted Sales')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.legend()
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / filename)
    plt.close()

def main():
    df = load_data(DATA_PATH)
    df = preprocess(df)
    exploratory_data_analysis(df)
    X, y = prepare_features(df)
    results, y_test, y_pred = train_and_evaluate(X, y, use_random_forest=True)

    # For plotting, get the test dates (last len(y_test) dates)
    test_dates = df['Date'].iloc[-len(y_test):]
    plot_actual_vs_predicted(test_dates, y_test, y_pred, filename='actual_vs_predicted.png')

    # Save model metrics to a CSV
    metrics_df = pd.DataFrame({k: v for k, v in results.items()}).T
    metrics_df.to_csv(SCREENSHOTS_DIR / 'model_metrics.csv')
    print('\nSaved plots and metrics to screenshots folder.')

if __name__ == '__main__':
    main()
