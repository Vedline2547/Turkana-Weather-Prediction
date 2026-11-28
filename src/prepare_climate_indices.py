
import pandas as pd

# 1. Read ONI data
oni = pd.read_csv(
    "data/raw/climate_indices/oni.txt",
    sep=r"\s+",
    skiprows=1,
    names=["season", "year", "total", "oni"]
)

# Assign each 3-month season to its middle month
season_months = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4,
    "AMJ": 5, "MJJ": 6, "JJA": 7, "JAS": 8,
    "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12
}

oni["month"] = oni["season"].map(season_months)

oni["time"] = pd.to_datetime(
    dict(year=oni["year"], month=oni["month"], day=1)
)

oni = oni[["time", "oni"]]

# 2. Read DMI data
dmi = pd.read_csv(
    "data/raw/climate_indices/dmi.csv",
    skipinitialspace=True,
    na_values=[-9999]
)

dmi.columns = ["time", "dmi"]
dmi["time"] = pd.to_datetime(dmi["time"])

# 3. Merge ONI and DMI
climate = pd.merge(oni, dmi, on="time", how="inner")

# 4. Keep the rainfall study period
climate = climate[
    (climate["time"] >= "1981-01-01") &
    (climate["time"] <= "2025-12-01")
]

# 5. Save
climate.to_csv(
    "data/processed/climate_indices.csv",
    index=False
)

print("\nClimate indices prepared successfully!")
print(climate.head())
print("\nDataset information:")
print(climate.info())
print("\nMissing values:")
print(climate.isnull().sum())
print("\nDate range:")
print(climate["time"].min(), "to", climate["time"].max())
print("\nNumber of records:", len(climate))
