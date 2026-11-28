
import os
import pickle
import pandas as pd
from sklearn.linear_model import LinearRegression

# Load historical data
df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")

df["time"] = pd.to_datetime(df["time"])
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

# Calculate annual October-December rainfall
short_rains = df[df["month"].isin([10, 11, 12])]

annual = short_rains.groupby("year").agg(
    rainfall_mm=("rainfall_mm", "sum")
).reset_index()

# Extract August DMI
august_dmi = df[df["month"] == 8][["year", "dmi"]]
august_dmi = august_dmi.rename(
    columns={"dmi": "august_dmi"}
)

annual = annual.merge(august_dmi, on="year", how="inner")

# Create previous-year rainfall feature
annual["previous_rainfall"] = annual["rainfall_mm"].shift(1)

annual = annual.dropna().reset_index(drop=True)

# Define features and target
features = ["previous_rainfall", "august_dmi"]

X = annual[features]
y = annual["rainfall_mm"]

# Train final model
model = LinearRegression()
model.fit(X, y)

# Save model and metadata
os.makedirs("models", exist_ok=True)

model_data = {
    "model": model,
    "features": features,
    "training_start_year": int(annual["year"].min()),
    "training_end_year": int(annual["year"].max()),
    "training_samples": len(annual),
    "target": "October-December rainfall (mm)"
}

with open("models/turkana_dmi_model.pkl", "wb") as file:
    pickle.dump(model_data, file)

print("FINAL MODEL TRAINED SUCCESSFULLY")
print("Training period:", annual["year"].min(), "-", annual["year"].max())
print("Training samples:", len(annual))
print("Intercept:", round(model.intercept_, 4))

for feature, coefficient in zip(features, model.coef_):
    print(f"{feature}: {coefficient:.4f}")

print("\nModel saved to models/turkana_dmi_model.pkl")
