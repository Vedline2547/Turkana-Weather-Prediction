
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")
df["time"] = pd.to_datetime(df["time"])

df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

# Annual October-December rainfall
short_rains = df[df["month"].isin([10, 11, 12])]

annual = short_rains.groupby("year").agg(
    rainfall_mm=("rainfall_mm", "sum")
).reset_index()

# August DMI, available before the short rains
august_dmi = df[df["month"] == 8][["year", "dmi"]]
august_dmi = august_dmi.rename(columns={"dmi": "august_dmi"})

# Previous year's short-rains total
annual["previous_rainfall"] = annual["rainfall_mm"].shift(1)

# Combine predictors
annual = annual.merge(august_dmi, on="year", how="inner")
annual = annual.dropna().reset_index(drop=True)

# Chronological split
split = int(len(annual) * 0.7)

train = annual.iloc[:split]
test = annual.iloc[split:]

y_train = train["rainfall_mm"]
y_test = test["rainfall_mm"]

# Baseline: previous year's rainfall
X_train_base = train[["previous_rainfall"]]
X_test_base = test[["previous_rainfall"]]

# Forecast model: previous rainfall + August DMI
X_train_climate = train[["previous_rainfall", "august_dmi"]]
X_test_climate = test[["previous_rainfall", "august_dmi"]]

models = {
    "Baseline": (X_train_base, X_test_base),
    "August DMI Model": (X_train_climate, X_test_climate)
}

for name, (X_train, X_test) in models.items():

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=3,
        min_samples_leaf=3,
        random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n{name}")
    print("-" * 40)
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))
    print("R2:", round(r2_score(y_test, predictions), 4))

print("\nTraining:", train["year"].min(), "-", train["year"].max())
print("Testing:", test["year"].min(), "-", test["year"].max())
