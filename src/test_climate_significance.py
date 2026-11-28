
import pandas as pd
from scipy.stats import pearsonr, spearmanr

df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")

df["time"] = pd.to_datetime(df["time"])
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

short_rains = df[df["month"].isin([10, 11, 12])]

annual = short_rains.groupby("year").agg(
    rainfall_mm=("rainfall_mm", "sum"),
    oni=("oni", "mean"),
    dmi=("dmi", "mean")
).reset_index()

for index in ["oni", "dmi"]:
    pearson_r, pearson_p = pearsonr(
        annual[index], annual["rainfall_mm"]
    )

    spearman_r, spearman_p = spearmanr(
        annual[index], annual["rainfall_mm"]
    )

    print(f"\n{index.upper()}")
    print("-" * 40)
    print(f"Pearson correlation: {pearson_r:.4f}")
    print(f"Pearson p-value:     {pearson_p:.6f}")
    print(f"Spearman correlation: {spearman_r:.4f}")
    print(f"Spearman p-value:     {spearman_p:.6f}")
