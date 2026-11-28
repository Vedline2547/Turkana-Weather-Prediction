
import pandas as pd

# 1. Load Turkana rainfall data
rainfall = pd.read_csv("data/processed/turkana_monthly_rainfall.csv")
rainfall["time"] = pd.to_datetime(rainfall["time"])

rainfall = rainfall[["time", "rainfall_mm"]]

# 2. Load climate indices
climate = pd.read_csv("data/processed/climate_indices.csv")
climate["time"] = pd.to_datetime(climate["time"])

# 3. Merge using monthly dates
combined = pd.merge(
    rainfall,
    climate,
    on="time",
    how="inner"
)

# 4. Sort chronologically
combined = combined.sort_values("time").reset_index(drop=True)

# 5. Save combined dataset
combined.to_csv(
    "data/processed/turkana_rainfall_climate.csv",
    index=False
)

# 6. Inspect results
print("\nCombined dataset:")
print(combined.head(10))

print("\nDataset information:")
print(combined.info())

print("\nMissing values:")
print(combined.isnull().sum())

print("\nDate range:")
print(combined["time"].min(), "to", combined["time"].max())

print("\nTotal records:", len(combined))
