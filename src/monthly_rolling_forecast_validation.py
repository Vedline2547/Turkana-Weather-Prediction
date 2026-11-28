
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load updated monthly rainfall dataset
df = pd.read_csv(
    "data/processed/turkana_monthly_model_data.csv"
)

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

# Features available without future climate-index data
features = [
    "month",
    "rainfall_lag_1",
    "rainfall_lag_2",
    "rainfall_lag_3",
    "rainfall_lag_12",
    "rainfall_rolling_3"
]

# Forecast configuration
initial_train_size = 360
forecast_horizon = 12
step_size = 12

actuals = []
predictions = []
forecast_dates = []

forecast_origins = 0
full_12_month_origins = 0
partial_origins = 0

# Expanding-window recursive validation
for start in range(
    initial_train_size,
    len(df),
    step_size
):

    current_horizon = min(
        forecast_horizon,
        len(df) - start
    )

    forecast_origins += 1

    if current_horizon == forecast_horizon:
        full_12_month_origins += 1
    else:
        partial_origins += 1

    train = df.iloc[:start]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        train[features],
        train["rainfall_mm"]
    )

    # Rainfall known at the forecast origin
    history = df["rainfall_mm"].iloc[:start].tolist()

    # Generate recursive predictions
    for i in range(current_horizon):

        target_position = start + i

        target_month = df.loc[
            target_position, "time"
        ].month

        row = pd.DataFrame([{
            "month": target_month,
            "rainfall_lag_1": history[-1],
            "rainfall_lag_2": history[-2],
            "rainfall_lag_3": history[-3],
            "rainfall_lag_12": history[-12],
            "rainfall_rolling_3": np.mean(history[-3:])
        }])

        prediction = model.predict(
            row[features]
        )[0]

        # Rainfall cannot be negative
        prediction = max(0, prediction)

        actual = df.loc[
            target_position, "rainfall_mm"
        ]

        predictions.append(prediction)
        actuals.append(actual)
        forecast_dates.append(
            df.loc[target_position, "time"]
        )

        # Feed prediction into the next forecast step
        history.append(prediction)

# Calculate validation metrics
mae = mean_absolute_error(
    actuals, predictions
)

rmse = np.sqrt(
    mean_squared_error(actuals, predictions)
)

r2 = r2_score(
    actuals, predictions
)

print("\nRECURSIVE FORECAST VALIDATION")
print("=" * 50)

print("Dataset period:",
      df["time"].min().date(),
      "to",
      df["time"].max().date())

print("Forecast origins:", forecast_origins)
print("Full 12-month origins:", full_12_month_origins)
print("Partial origins:", partial_origins)
print("Total predictions:", len(actuals))

print("\nOverall Performance")
print("-" * 35)
print("MAE:", round(mae, 2), "mm")
print("RMSE:", round(rmse, 2), "mm")
print("R2:", round(r2, 4))

# Save detailed predictions
results = pd.DataFrame({
    "time": forecast_dates,
    "actual_rainfall_mm": actuals,
    "predicted_rainfall_mm": predictions
})

results["forecast_error_mm"] = (
    results["actual_rainfall_mm"]
    - results["predicted_rainfall_mm"]
)

results.to_csv(
    "data/processed/monthly_recursive_predictions.csv",
    index=False
)

print("\nValidation predictions saved successfully.")

print("\nValidation date range:")
print(results["time"].min(), "to", results["time"].max())

