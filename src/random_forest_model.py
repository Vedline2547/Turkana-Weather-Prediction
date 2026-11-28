
# ==========================================
# TURKANA COUNTY RAINFALL PREDICTION
# RANDOM FOREST REGRESSION
# ==========================================

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 2. LOAD AND PREPARE DATA
# ==========================================

df = pd.read_csv("data/processed/turkana_monthly_rainfall.csv")

df = df[["time", "rainfall_mm"]]

df["time"] = pd.to_datetime(df["time"])

df = df.sort_values("time").reset_index(drop=True)


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

# Extract calendar month
df["month"] = df["time"].dt.month

# Lag features
df["lag_1"] = df["rainfall_mm"].shift(1)
df["lag_2"] = df["rainfall_mm"].shift(2)
df["lag_3"] = df["rainfall_mm"].shift(3)
df["lag_6"] = df["rainfall_mm"].shift(6)
df["lag_12"] = df["rainfall_mm"].shift(12)

# Rolling averages based on previous observations
df["rolling_mean_3"] = (
    df["rainfall_mm"].shift(1).rolling(window=3).mean()
)

df["rolling_mean_6"] = (
    df["rainfall_mm"].shift(1).rolling(window=6).mean()
)

df["rolling_mean_12"] = (
    df["rainfall_mm"].shift(1).rolling(window=12).mean()
)

# Remove missing values created by lag features
df = df.dropna().reset_index(drop=True)


# ==========================================
# 4. DEFINE FEATURES AND TARGET
# ==========================================

features = [
    "month",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_12"
]

X = df[features]
y = df["rainfall_mm"]


# ==========================================
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

train_mask = df["time"] <= "2016-12-01"
test_mask = df["time"] > "2016-12-01"

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

y_test = y.loc[test_mask]

print("Training data:", X_train.shape)
print("Testing data:", y_test.shape)


# ==========================================
# 6. TRAIN RANDOM FOREST MODEL
# ==========================================

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")


# ==========================================
# 7. RECURSIVE FORECASTING
# ==========================================

# Historical rainfall up to December 2016
history = list(
    df.loc[train_mask, "rainfall_mm"].values
)

recursive_predictions = []

# Forecast each test month
test_dates = df.loc[test_mask, "time"]

for date in test_dates:

    next_features = pd.DataFrame([{
        "month": date.month,
        "lag_1": history[-1],
        "lag_2": history[-2],
        "lag_3": history[-3],
        "lag_6": history[-6],
        "lag_12": history[-12],
        "rolling_mean_3": np.mean(history[-3:]),
        "rolling_mean_6": np.mean(history[-6:]),
        "rolling_mean_12": np.mean(history[-12:])
    }])

    prediction = rf_model.predict(next_features)[0]

    recursive_predictions.append(prediction)

    # Feed prediction into history for the next month
    history.append(prediction)


# ==========================================
# 8. CREATE RESULTS DATAFRAME
# ==========================================

rf_results = pd.DataFrame({
    "time": test_dates.values,
    "actual": y_test.values,
    "predicted": recursive_predictions
})

print("\nFirst 12 Recursive Predictions:")
print(rf_results.head(12))


# ==========================================
# 9. MODEL EVALUATION
# ==========================================

rf_mae = mean_absolute_error(
    rf_results["actual"],
    rf_results["predicted"]
)

rf_rmse = np.sqrt(
    mean_squared_error(
        rf_results["actual"],
        rf_results["predicted"]
    )
)

rf_r2 = r2_score(
    rf_results["actual"],
    rf_results["predicted"]
)

print("\nRandom Forest Recursive Evaluation Results")
print("-------------------------------------------")
print(f"MAE:  {rf_mae:.2f} mm")
print(f"RMSE: {rf_rmse:.2f} mm")
print(f"R²:   {rf_r2:.4f}")


# ==========================================
# 10. ACTUAL VS PREDICTED RAINFALL
# ==========================================

plt.figure(figsize=(15, 6))

plt.plot(
    rf_results["time"],
    rf_results["actual"],
    label="Actual Rainfall",
    linewidth=1
)

plt.plot(
    rf_results["time"],
    rf_results["predicted"],
    label="Random Forest Forecast",
    linewidth=1
)

plt.title(
    "Turkana County Rainfall: Actual vs Recursive Forecast (2017–2025)"
)

plt.xlabel("Year")
plt.ylabel("Rainfall (mm)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

