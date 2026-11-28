
import pandas as pd

df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")
df["time"] = pd.to_datetime(df["time"])
df["month"] = df["time"].dt.month

seasons = {
    "Long rains (Mar-May)": [3, 4, 5],
    "Short rains (Oct-Dec)": [10, 11, 12],
    "Jan-Feb": [1, 2],
    "Jun-Sep": [6, 7, 8, 9]
}

print("\nSEASONAL CLIMATE-RAINFALL CORRELATIONS")
print("=" * 60)

for season, months in seasons.items():
    subset = df[df["month"].isin(months)]

    oni_corr = subset["rainfall_mm"].corr(subset["oni"])
    dmi_corr = subset["rainfall_mm"].corr(subset["dmi"])

    print(f"\n{season}")
    print(f"Observations: {len(subset)}")
    print(f"ONI correlation: {oni_corr:.4f}")
    print(f"DMI correlation: {dmi_corr:.4f}")
