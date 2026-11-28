
# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/processed/turkana_monthly_rainfall.csv")

# Keep only relevant columns
df = df[["time", "rainfall_mm"]]

# Convert time to datetime
df["time"] = pd.to_datetime(df["time"])

# Set time as index
df = df.set_index("time")

# Display dataset
# print("\nFirst five observations:")
# print(df.head())

# # Check for missing values
# print("\nMissing values:")
# print(df.isnull().sum())

# Statistical summary
# print("\nStatistical summary:")
# print(df.describe())

# Plot monthly rainfall over time
# plt.figure(figsize=(15, 6))

df["rainfall_mm"].plot(color="blue", linewidth=0.8)

# plt.title("Monthly Rainfall in Turkana County (1981–2025)")
# plt.xlabel("Year")
# plt.ylabel("Rainfall (mm)")
# plt.grid(alpha=0.3)

# plt.tight_layout()
# plt.show()


# Seasonal decomposition
decomposition = seasonal_decompose(
    df["rainfall_mm"],
    model="additive",
    period=12
)

# # Plot decomposition components
# fig = decomposition.plot()
# fig.set_size_inches(15, 10)

# plt.suptitle(
#     "Seasonal Decomposition of Turkana Monthly Rainfall",
#     fontsize=14
# )

# plt.tight_layout()
# plt.show()


# Rainfall variability analysis

# Calculate monthly percentage change
df["Rainfall_Change"] = df["rainfall_mm"].pct_change() * 100

# Calculate rolling standard deviation (12-month window)
df["Rainfall_Volatility"] = df["rainfall_mm"].rolling(window=12).std()

# # Plot rainfall and variability
# df[["rainfall_mm", "Rainfall_Volatility"]].plot(
#     subplots=True,
#     color="blue",
#     figsize=(15, 8)
# )

# plt.suptitle("Rainfall Variability Analysis - Turkana County")
# plt.tight_layout()
# plt.show()


# Moving average analysis

df["MA3"] = df["rainfall_mm"].rolling(window=3).mean()
df["MA12"] = df["rainfall_mm"].rolling(window=12).mean()

# Plot rainfall and moving averages
df[["rainfall_mm", "MA3", "MA12"]].plot(
    figsize=(15, 7),
    linewidth=1
)

# plt.title("Monthly Rainfall Moving Averages - Turkana County")
# plt.xlabel("Year")
# plt.ylabel("Rainfall (mm)")
# plt.legend(["Actual Rainfall", "3-Month MA", "12-Month MA"])
# plt.grid(alpha=0.3)

# plt.tight_layout()
# plt.show()


# Monthly rainfall distribution analysis

# Extract month from datetime index
df["Month"] = df.index.month

# Calculate average rainfall for each calendar month
monthly_rainfall = df.groupby("Month")["rainfall_mm"].mean()

# Plot average monthly rainfall
# plt.figure(figsize=(12, 6))

# monthly_rainfall.plot(kind="bar", color="steelblue")

# plt.title("Average Monthly Rainfall Distribution in Turkana County (1981–2025)")
# plt.xlabel("Month")
# plt.ylabel("Average Rainfall (mm)")
# plt.xticks(
#     ticks=range(12),
#     labels=[
#         "Jan", "Feb", "Mar", "Apr", "May", "Jun",
#         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
#     ],
#     rotation=0
# )

# plt.grid(axis="y", alpha=0.3)
# plt.tight_layout()
# plt.show()

# print("\nAverage rainfall by month:")
# print(monthly_rainfall)


# Prepare data for Prophet

prophet_df = df.reset_index()[["time", "rainfall_mm"]]

prophet_df.rename(
    columns={
        "time": "ds",
        "rainfall_mm": "y"
    },
    inplace=True
)

# print("\nProphet dataset:")
# print(prophet_df.head())

# print("\nDataset shape:", prophet_df.shape)


# Initialize Prophet model

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
    seasonality_mode="additive"
)

# Fit model
model.fit(prophet_df)


# Generate future dates for 12 months
future = model.make_future_dataframe(
    periods=12,
    freq="MS"
)

# Generate predictions
forecast = model.predict(future)

print("\nForecast:")
print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(12))
# Visualize rainfall forecast
# fig = model.plot(forecast)

# plt.title("Turkana County Monthly Rainfall Forecast (2026)")
# plt.xlabel("Year")
# plt.ylabel("Rainfall (mm)")

# plt.show()
# Visualize forecast components
# fig = model.plot_components(forecast)

# plt.show()
# Chronological train-test split

split_index = int(len(prophet_df) * 0.8)

train = prophet_df.iloc[:split_index]
test = prophet_df.iloc[split_index:]

# print("Training observations:", len(train))
# print("Testing observations:", len(test))

# print("Training period:", train["ds"].min(), "to", train["ds"].max())
# print("Testing period:", test["ds"].min(), "to", test["ds"].max())

# Initialize evaluation model

eval_model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
    seasonality_mode="additive"
)

# Train using historical training data
eval_model.fit(train)

# Generate predictions for the testing period

test_forecast = eval_model.predict(
    test[["ds"]]
)

# Compare actual and predicted rainfall

results = test[["ds", "y"]].copy()
results["predicted"] = test_forecast["yhat"].values

print("\nActual vs Predicted Rainfall:")
print(results.head(12))

# Model evaluation

mae = mean_absolute_error(results["y"], results["predicted"])

rmse = np.sqrt(
    mean_squared_error(results["y"], results["predicted"])
)

r2 = r2_score(results["y"], results["predicted"])

# print("\nModel Evaluation Results")
# print(f"MAE:  {mae:.2f} mm")
# print(f"RMSE: {rmse:.2f} mm")
# print(f"R²:   {r2:.4f}")


# Seasonal climatology baseline

# Extract calendar month
train["month"] = pd.to_datetime(train["ds"]).dt.month
results["month"] = pd.to_datetime(results["ds"]).dt.month

# Calculate average rainfall for each month using training data
monthly_averages = train.groupby("month")["y"].mean()

# Generate baseline predictions
results["baseline_prediction"] = results["month"].map(monthly_averages)

# print("\nSeasonal Climatology Predictions:")
# print(results[["ds", "y", "predicted", "baseline_prediction"]].head(12))


# Evaluate baseline model

baseline_mae = mean_absolute_error(
    results["y"],
    results["baseline_prediction"]
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        results["y"],
        results["baseline_prediction"]
    )
)

baseline_r2 = r2_score(
    results["y"],
    results["baseline_prediction"]
)

# print("\nBaseline Evaluation Results")
# print(f"MAE:  {baseline_mae:.2f} mm")
# print(f"RMSE: {baseline_rmse:.2f} mm")
# print(f"R²:   {baseline_r2:.4f}")

# Model comparison

comparison = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R²"],
    "Prophet": [mae, rmse, r2],
    "Seasonal Baseline": [
        baseline_mae,
        baseline_rmse,
        baseline_r2
    ]
})

print("\nModel Comparison:")
print(comparison)