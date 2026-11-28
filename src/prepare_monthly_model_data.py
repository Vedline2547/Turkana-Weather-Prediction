import pandas as pd

df = pd.read_csv("data/processed/turkana_monthly_rainfall.csv")

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

df["rainfall_lag_1"] = df["rainfall_mm"].shift(1)
df["rainfall_lag_2"] = df["rainfall_mm"].shift(2)
df["rainfall_lag_3"] = df["rainfall_mm"].shift(3)
df["rainfall_lag_12"] = df["rainfall_mm"].shift(12)

df["rainfall_rolling_3"] = (
    df["rainfall_mm"].shift(1).rolling(3).mean()
)

df = df.dropna().reset_index(drop=True)

df.to_csv(
    "data/processed/turkana_monthly_model_data.csv",
    index=False
)

print("Monthly modelling dataset prepared!")
print("Records:", len(df))
print("Start:", df["time"].min())
print("End:", df["time"].max())
print("\nColumns:", df.columns.tolist())
