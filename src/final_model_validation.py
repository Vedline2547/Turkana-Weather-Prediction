
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load rainfall and climate data
df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")

df["time"] = pd.to_datetime(df["time"])
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

# 2. Calculate annual October-December rainfall
short_rains = df[df["month"].isin([10, 11, 12])]

annual = short_rains.groupby("year").agg(
    rainfall_mm=("rainfall_mm", "sum")
).reset_index()

# 3. Extract August DMI
august_dmi = df[df["month"] == 8][["year", "dmi"]]
august_dmi = august_dmi.rename(
    columns={"dmi": "august_dmi"}
)

annual = annual.merge(august_dmi, on="year", how="inner")

# 4. Add previous year's rainfall
annual["previous_rainfall"] = annual["rainfall_mm"].shift(1)

annual = annual.dropna().reset_index(drop=True)

# 5. Expanding-window validation
minimum_training_years = 25

actual = []
historical_predictions = []
baseline_predictions = []
dmi_predictions = []
prediction_years = []

for i in range(minimum_training_years, len(annual)):

    train = annual.iloc[:i]
    test = annual.iloc[[i]]

    y_train = train["rainfall_mm"]
    y_test = test["rainfall_mm"].iloc[0]

    # Historical average baseline
    historical_pred = y_train.mean()

    # Linear baseline: previous rainfall only
    baseline = LinearRegression()
    baseline.fit(
        train[["previous_rainfall"]],
        y_train
    )

    baseline_pred = baseline.predict(
        test[["previous_rainfall"]]
    )[0]

    # Final candidate: previous rainfall + August DMI
    model = LinearRegression()
    model.fit(
        train[["previous_rainfall", "august_dmi"]],
        y_train
    )

    dmi_pred = model.predict(
        test[["previous_rainfall", "august_dmi"]]
    )[0]

    actual.append(y_test)
    historical_predictions.append(historical_pred)
    baseline_predictions.append(baseline_pred)
    dmi_predictions.append(dmi_pred)
    prediction_years.append(test["year"].iloc[0])


# 6. Evaluate models
def evaluate(name, predictions):

    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    r2 = r2_score(actual, predictions)

    print(f"\n{name}")
    print("-" * 45)
    print(f"MAE:  {mae:.2f} mm")
    print(f"RMSE: {rmse:.2f} mm")
    print(f"R2:   {r2:.4f}")


print("\nFINAL MODEL VALIDATION")
print("=" * 45)

evaluate("Historical Average", historical_predictions)
evaluate("Linear Baseline", baseline_predictions)
evaluate("Linear Regression + August DMI", dmi_predictions)

# 7. Save predictions
comparison = pd.DataFrame({
    "year": prediction_years,
    "actual": actual,
    "historical_prediction": historical_predictions,
    "baseline_prediction": baseline_predictions,
    "dmi_prediction": dmi_predictions
})

comparison.to_csv(
    "data/processed/final_model_validation.csv",
    index=False
)

print("\nValidation period:", prediction_years[0], "-", prediction_years[-1])
print("Number of predictions:", len(actual))
print("Results saved successfully.")
