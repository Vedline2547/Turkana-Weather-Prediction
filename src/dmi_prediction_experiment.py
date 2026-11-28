
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")
df["time"] = pd.to_datetime(df["time"])
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

# Extract October-December rainfall
short_rains = df[df["month"].isin([10, 11, 12])]

annual = short_rains.groupby("year").agg(
    rainfall_mm=("rainfall_mm", "sum"),
    dmi=("dmi", "mean")
).reset_index()

# Previous year's rainfall is known at prediction time
annual["previous_rainfall"] = annual["rainfall_mm"].shift(1)

annual = annual.dropna().reset_index(drop=True)

# Chronological split: first 70% train, remaining 30% test
split = int(len(annual) * 0.7)

train = annual.iloc[:split]
test = annual.iloc[split:]

# Baseline model: historical rainfall only
X_train_base = train[["previous_rainfall"]]
X_test_base = test[["previous_rainfall"]]

# Climate model: historical rainfall + DMI
X_train_climate = train[["previous_rainfall", "dmi"]]
X_test_climate = test[["previous_rainfall", "dmi"]]

y_train = train["rainfall_mm"]
y_test = test["rainfall_mm"]

# Train models
baseline = RandomForestRegressor(
    n_estimators=200,
    max_depth=3,
    min_samples_leaf=3,
    random_state=42
)

climate_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=3,
    min_samples_leaf=3,
    random_state=42
)

baseline.fit(X_train_base, y_train)
climate_model.fit(X_train_climate, y_train)

# Predictions
baseline_pred = baseline.predict(X_test_base)
climate_pred = climate_model.predict(X_test_climate)

# Evaluation
for name, predictions in [
    ("Baseline", baseline_pred),
    ("DMI Climate Model", climate_pred)
]:
    print(f"\n{name}")
    print("-" * 40)
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))
    print("R2:", round(r2_score(y_test, predictions), 4))

print("\nTraining years:", train["year"].min(), "-", train["year"].max())
print("Testing years:", test["year"].min(), "-", test["year"].max())
