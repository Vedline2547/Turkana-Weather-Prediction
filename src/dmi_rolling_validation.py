
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load monthly data
df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")
df["time"] = pd.to_datetime(df["time"])
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

# Annual October-December rainfall
short_rains = df[df["month"].isin([10, 11, 12])]

annual = short_rains.groupby("year").agg(
    rainfall_mm=("rainfall_mm", "sum")
).reset_index()

# August DMI for each year
august_dmi = df[df["month"] == 8][["year", "dmi"]]
august_dmi = august_dmi.rename(columns={"dmi": "august_dmi"})

annual = annual.merge(august_dmi, on="year", how="inner")

# Previous year's rainfall
annual["previous_rainfall"] = annual["rainfall_mm"].shift(1)
annual = annual.dropna().reset_index(drop=True)

# Expanding-window validation
minimum_training_years = 25

actual = []
baseline_predictions = []
dmi_predictions = []
prediction_years = []

for i in range(minimum_training_years, len(annual)):

    train = annual.iloc[:i]
    test = annual.iloc[[i]]

    y_train = train["rainfall_mm"]
    y_test = test["rainfall_mm"].iloc[0]

    # Baseline: previous rainfall only
    baseline = RandomForestRegressor(
        n_estimators=200,
        max_depth=3,
        min_samples_leaf=3,
        random_state=42
    )

    baseline.fit(train[["previous_rainfall"]], y_train)

    baseline_pred = baseline.predict(
        test[["previous_rainfall"]]
    )[0]

    # Climate model: previous rainfall + August DMI
    climate_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=3,
        min_samples_leaf=3,
        random_state=42
    )

    climate_model.fit(
        train[["previous_rainfall", "august_dmi"]],
        y_train
    )

    dmi_pred = climate_model.predict(
        test[["previous_rainfall", "august_dmi"]]
    )[0]

    actual.append(y_test)
    baseline_predictions.append(baseline_pred)
    dmi_predictions.append(dmi_pred)
    prediction_years.append(test["year"].iloc[0])


# Evaluation
def evaluate(name, predictions):
    print(f"\n{name}")
    print("-" * 40)
    print("MAE:", round(mean_absolute_error(actual, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(actual, predictions)), 2))
    print("R2:", round(r2_score(actual, predictions), 4))


evaluate("Baseline", baseline_predictions)
evaluate("August DMI Model", dmi_predictions)

print("\nValidation years:", prediction_years[0], "-", prediction_years[-1])
print("Number of predictions:", len(actual))

# Save year-by-year predictions
comparison = pd.DataFrame({
    "year": prediction_years,
    "actual": actual,
    "baseline_prediction": baseline_predictions,
    "dmi_prediction": dmi_predictions
})

comparison.to_csv(
    "data/processed/dmi_rolling_predictions.csv",
    index=False
)

print("\nPredictions saved successfully.")
