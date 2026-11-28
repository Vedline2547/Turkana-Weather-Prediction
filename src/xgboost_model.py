
# ==========================================
# TURKANA COUNTY RAINFALL PREDICTION
# XGBOOST REGRESSION
# ==========================================

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBRegressor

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

# Rolling averages using previous observations
df["rolling_mean_3"] = (
    df["rainfall_mm"].shift(1).rolling(window=3).mean()
)

df["rolling_mean_6"] = (
    df["rainfall_mm"].shift(1).rolling(window=6).mean()
)

df["rolling_mean_12"] = (
    df["rainfall_mm"].shift(1).rolling(window=12).mean()
)

# Remove missing values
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

test_dates = df.loc[test_mask, "time"]

print("Training data:", X_train.shape)
print("Testing data:", y_test.shape)


# ==========================================
# 6. INITIALIZE XGBOOST MODEL
# ==========================================

xgb_model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=3,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 7. TRAIN MODEL
# ==========================================

xgb_model.fit(X_train, y_train)

print("\nXGBoost model trained successfully!")


# ==========================================
# 8. RECURSIVE FORECASTING
# ==========================================

# Historical rainfall up to December 2016
history = list(
    df.loc[train_mask, "rainfall_mm"].values
)

recursive_predictions = []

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

    prediction = xgb_model.predict(next_features)[0]

    recursive_predictions.append(prediction)

    # Feed prediction into history
    history.append(prediction)


# ==========================================
# 9. CREATE RESULTS DATAFRAME
# ==========================================

xgb_results = pd.DataFrame({
    "time": test_dates.values,
    "actual": y_test.values,
    "predicted": recursive_predictions
})

print("\nFirst 12 Recursive Predictions:")
print(xgb_results.head(12))


# ==========================================
# 10. EVALUATE MODEL
# ==========================================

xgb_mae = mean_absolute_error(
    xgb_results["actual"],
    xgb_results["predicted"]
)

xgb_rmse = np.sqrt(
    mean_squared_error(
        xgb_results["actual"],
        xgb_results["predicted"]
    )
)

xgb_r2 = r2_score(
    xgb_results["actual"],
    xgb_results["predicted"]
)

print("\nXGBoost Recursive Evaluation Results")
print("------------------------------------")
print(f"MAE:  {xgb_mae:.2f} mm")
print(f"RMSE: {xgb_rmse:.2f} mm")
print(f"R²:   {xgb_r2:.4f}")


# ==========================================
# 11. ACTUAL VS PREDICTED VISUALIZATION
# ==========================================

plt.figure(figsize=(15, 6))

plt.plot(
    xgb_results["time"],
    xgb_results["actual"],
    label="Actual Rainfall",
    linewidth=1
)

plt.plot(
    xgb_results["time"],
    xgb_results["predicted"],
    label="XGBoost Forecast",
    linewidth=1
)

plt.title(
    "Turkana County Rainfall: Actual vs XGBoost Forecast (2017–2025)"
)

plt.xlabel("Year")
plt.ylabel("Rainfall (mm)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
