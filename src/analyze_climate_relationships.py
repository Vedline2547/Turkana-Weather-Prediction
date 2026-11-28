
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# Load combined dataset
df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")

# Overall correlations
print("\nOVERALL CLIMATE-RAINFALL RELATIONSHIPS")
print("=" * 55)

for index in ["oni", "dmi"]:
    pearson, _ = pearsonr(df[index], df["rainfall_mm"])
    spearman, _ = spearmanr(df[index], df["rainfall_mm"])

    print(f"\n{index.upper()}")
    print(f"Pearson correlation:  {pearson:.4f}")
    print(f"Spearman correlation: {spearman:.4f}")

# Lagged correlations
print("\n\nLAGGED CORRELATIONS")
print("=" * 55)

for index in ["oni", "dmi"]:
    print(f"\n{index.upper()}")

    for lag in range(7):
        shifted_index = df[index].shift(lag)
        correlation = df["rainfall_mm"].corr(shifted_index)

        print(f"Lag {lag} month(s): {correlation:.4f}")

# Save correlation results
results = []

for index in ["oni", "dmi"]:
    for lag in range(7):
        correlation = df["rainfall_mm"].corr(
            df[index].shift(lag)
        )

        results.append({
            "climate_index": index.upper(),
            "lag_months": lag,
            "correlation": correlation
        })

pd.DataFrame(results).to_csv(
    "data/processed/climate_correlations.csv",
    index=False
)

print("\nResults saved to data/processed/climate_correlations.csv")
