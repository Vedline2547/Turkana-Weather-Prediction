
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("data/processed/turkana_rainfall_climate.csv")
df["time"] = pd.to_datetime(df["time"])
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

short_rains = df[df["month"].isin([10, 11, 12])]

annual = short_rains.groupby("year").agg(
    rainfall_mm=("rainfall_mm", "sum")
).reset_index()

august_dmi = df[df["month"] == 8][["year", "dmi"]]
august_dmi = august_dmi.rename(columns={"dmi": "august_dmi"})

annual = annual.merge(august_dmi, on="year")
annual["previous_rainfall"] = annual["rainfall_mm"].shift(1)
annual = annual.dropna().reset_index(drop=True)

# Use the first 25 years, matching the initial training window
train = annual.iloc[:25]

X = train[["previous_rainfall", "august_dmi"]]
y = train["rainfall_mm"]

model = LinearRegression()
model.fit(X, y)

print("Linear Regression Coefficients")
print("--------------------------------")
print("Intercept:", round(model.intercept_, 4))

for feature, coefficient in zip(X.columns, model.coef_):
    print(f"{feature}: {coefficient:.4f}")
