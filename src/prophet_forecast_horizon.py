
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/processed/turkana_monthly_rainfall.csv")

df = df[["time", "rainfall_mm"]]

df["time"] = pd.to_datetime(df["time"])

# Prepare Prophet format
df = df.rename(columns={
    "time": "ds",
    "rainfall_mm": "y"
})

df = df.sort_values("ds").reset_index(drop=True)

# print(df.head())
# print("\nDataset shape:", df.shape)
# print("Period:", df["ds"].min(), "to", df["ds"].max())

# Forecast horizons (months)
horizons = [1, 3, 6, 12]

# Rolling-origin settings
initial_train_size = 360  # First 30 years
step_size = 12            # Move forward one year

results = []

for horizon in horizons:

    actual_values = []
    predicted_values = []

    for start in range(
        initial_train_size,
        len(df) - horizon + 1,
        step_size
    ):

        # Training data available at forecast origin
        train = df.iloc[:start].copy()

        # Future observations to forecast
        future = df.iloc[start:start + horizon][["ds"]].copy()

        # Configure Prophet
        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="additive",
            changepoint_prior_scale=0.5,
            seasonality_prior_scale=10.0
        )

        model.add_seasonality(
            name="yearly",
            period=365.25,
            fourier_order=10
        )

        model.fit(train)

        forecast = model.predict(future)

        actual_values.extend(df.iloc[start:start + horizon]["y"].values)
        predicted_values.extend(forecast["yhat"].values)

    # Calculate metrics for this horizon
    mae = mean_absolute_error(actual_values, predicted_values)

    rmse = np.sqrt(
        mean_squared_error(actual_values, predicted_values)
    )

    r2 = r2_score(actual_values, predicted_values)

    results.append({
        "Forecast Horizon (Months)": horizon,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Number of Predictions": len(actual_values)
    })

# Display results
horizon_results = pd.DataFrame(results)

print("\nProphet Forecast Horizon Evaluation")
print(horizon_results.to_string(index=False))

