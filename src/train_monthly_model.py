
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

# Load monthly dataset
df = pd.read_csv("data/processed/turkana_monthly_model_data.csv")

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

# Features used by the validated recursive model
features = [
    "month",
    "rainfall_lag_1",
    "rainfall_lag_2",
    "rainfall_lag_3",
    "rainfall_lag_12",
    "rainfall_rolling_3"
]

X = df[features]
y = df["rainfall_mm"]

# Train final model using all available historical data
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

# Save model and metadata
model_package = {
    "model": model,
    "features": features,
    "training_start": str(df["time"].min().date()),
    "training_end": str(df["time"].max().date()),
    "training_samples": len(df),
    "forecast_horizon": 12,
    "target": "monthly_rainfall_mm"
}

joblib.dump(model_package, "models/turkana_monthly_model.pkl")

print("FINAL MONTHLY MODEL TRAINED")
print("Training records:", len(df))
print("Training period:", model_package["training_start"], "to", model_package["training_end"])
print("Model: Random Forest")
print("Forecast horizon: 12 months")
print("Saved: models/turkana_monthly_model.pkl")
