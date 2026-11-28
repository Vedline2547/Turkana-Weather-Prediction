
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")
df["time"] = pd.to_datetime(df["time"])
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

# Annual October-December rainfall
short_rains = df[df["month"].isin([10, 11, 12])]

annual = short_rains.groupby("year").agg(
    rainfall_mm=("rainfall_mm", "sum")
).reset_index()

# August DMI
august_dmi = df[df["month"] == 8][["year", "dmi"]]
august_dmi = august_dmi.rename(columns={"dmi": "august_dmi"})

annual = annual.merge(august_dmi, on="year", how="inner")

# Previous year's rainfall
annual["previous_rainfall"] = annual["rainfall_mm"].shift(1)
annual = annual.dropna().reset_index(drop=True)

minimum_training_years = 25

actual = []
baseline_predictions = []
linear_predictions = []
rf_predictions = []
prediction_years = []

for i in range(minimum_training_years, len(annual)):

    train = annual.iloc[:i]
    test = annual.iloc[[i]]

    y_train = train["rainfall_mm"]
    y_test = test["rainfall_mm"].iloc[0]

    # Baseline: previous rainfall only
    baseline = LinearRegression()
    baseline.fit(train[["previous_rainfall"]], y_train)

    baseline_pred = baseline.predict(
        test[["previous_rainfall"]]
    )[0]

    # Linear model: previous rainfall + August DMI
    linear_model = LinearRegression()
    linear_model.fit(
        train[["previous_rainfall", "august_dmi"]],
        y_train
    )

    linear_pred = linear_model.predict(
        test[["previous_rainfall", "august_dmi"]]
    )[0]

    # Random Forest: previous rainfall + August DMI
    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=3,
        min_samples_leaf=3,
        random_state=42
    )

    rf_model.fit(
        train[["previous_rainfall", "august_dmi"]],
        y_train
    )

    rf_pred = rf_model.predict(
        test[["previous_rainfall", "august_dmi"]]
    )[0]

    actual.append(y_test)
    baseline_predictions.append(baseline_pred)
    linear_predictions.append(linear_pred)
    rf_predictions.append(rf_pred)
    prediction_years.append(test["year"].iloc[0])


# Evaluation
def evaluate(name, predictions):
    print(f"\n{name}")
    print("-" * 40)
    print("MAE:", round(mean_absolute_error(actual, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(actual, predictions)), 2))
    print("R2:", round(r2_score(actual, predictions), 4))


evaluate("Linear Baseline", baseline_predictions)
evaluate("Linear Regression + August DMI", linear_predictions)
evaluate("Random Forest + August DMI", rf_predictions)

# Save predictions
comparison = pd.DataFrame({
    "year": prediction_years,
    "actual": actual,
    "baseline_prediction": baseline_predictions,
    "linear_dmi_prediction": linear_predictions,
    "rf_dmi_prediction": rf_predictions
})

comparison.to_csv(
    "data/processed/dmi_model_comparison.csv",
    index=False
)

print("\nValidation years:", prediction_years[0], "-", prediction_years[-1])
print("Number of predictions:", len(actual))
print("\nPredictions saved successfully.")
