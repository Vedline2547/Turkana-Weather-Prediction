
import pandas as pd

df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")
df["time"] = pd.to_datetime(df["time"])
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

seasons = {
    "Long rains (Mar-May)": [3, 4, 5],
    "Short rains (Oct-Dec)": [10, 11, 12]
}

for season, months in seasons.items():

    subset = df[df["month"].isin(months)]

    annual = subset.groupby("year").agg(
        rainfall_mm=("rainfall_mm", "sum"),
        oni=("oni", "mean"),
        dmi=("dmi", "mean")
    ).reset_index()

    print(f"\n{season}")
    print("=" * 50)
    print("Years:", len(annual))

    print(
        "ONI correlation:",
        round(annual["rainfall_mm"].corr(annual["oni"]), 4)
    )

    print(
        "DMI correlation:",
        round(annual["rainfall_mm"].corr(annual["dmi"]), 4)
    )
