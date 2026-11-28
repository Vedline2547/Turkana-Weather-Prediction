
# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/processed/turkana_monthly_rainfall.csv")

df = df[["time", "rainfall_mm"]]
df["time"] = pd.to_datetime(df["time"])

# Prepare Prophet data
prophet_df = df.rename(
    columns={
        "time": "ds",
        "rainfall_mm": "y"
    }
)

# Chronological train-test split
split_index = int(len(prophet_df) * 0.8)

train = prophet_df.iloc[:split_index].copy()
test = prophet_df.iloc[split_index:].copy()

# print("Training period:", train["ds"].min(), "to", train["ds"].max())
# print("Testing period:", test["ds"].min(), "to", test["ds"].max())
# print("Training observations:", len(train))
# print("Testing observations:", len(test))

# Define parameter combinations
changepoint_values = [0.001, 0.01, 0.05, 0.1, 0.5]
seasonality_values = [0.1, 1.0, 5.0, 10.0]

results = []

# Test different configurations
for cp in changepoint_values:
    for sp in seasonality_values:

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="additive",
            changepoint_prior_scale=cp,
            seasonality_prior_scale=sp
        )

        model.fit(train)

        # Fixed-origin forecast for the entire test period
        future = test[["ds"]].copy()
        forecast = model.predict(future)

        # Calculate metrics
        mae = mean_absolute_error(test["y"], forecast["yhat"])

        rmse = np.sqrt(
            mean_squared_error(test["y"], forecast["yhat"])
        )

        r2 = r2_score(test["y"], forecast["yhat"])

        results.append({
            "changepoint_prior_scale": cp,
            "seasonality_prior_scale": sp,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

# Display results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

# print("\nProphet Hyperparameter Optimization Results:")
# print(results_df.to_string(index=False))

# Best configuration
best_result = results_df.iloc[0]

# print("\nBest Configuration:")
# print(best_result)


# Test seasonality modes
seasonality_modes = ["additive", "multiplicative"]

mode_results = []

for mode in seasonality_modes:

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode=mode,
        changepoint_prior_scale=0.5,
        seasonality_prior_scale=10.0
    )

    model.fit(train)

    forecast = model.predict(test[["ds"]])

    mae = mean_absolute_error(test["y"], forecast["yhat"])

    rmse = np.sqrt(
        mean_squared_error(test["y"], forecast["yhat"])
    )

    r2 = r2_score(test["y"], forecast["yhat"])

    mode_results.append({
        "Seasonality Mode": mode,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

mode_df = pd.DataFrame(mode_results)

# print("\nSeasonality Mode Comparison:")
# print(mode_df)

# Test different yearly Fourier orders

fourier_orders = [3, 5, 8, 10, 15]

fourier_results = []

for order in fourier_orders:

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
        fourier_order=order
    )

    model.fit(train)

    forecast = model.predict(test[["ds"]])

    mae = mean_absolute_error(test["y"], forecast["yhat"])

    rmse = np.sqrt(
        mean_squared_error(test["y"], forecast["yhat"])
    )

    r2 = r2_score(test["y"], forecast["yhat"])

    fourier_results.append({
        "Fourier Order": order,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

fourier_df = pd.DataFrame(fourier_results)

print("\nYearly Seasonality Fourier Order Results:")
print(fourier_df.sort_values("MAE").to_string(index=False))



