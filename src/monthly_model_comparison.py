
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Load prepared dataset
df = pd.read_csv("data/processed/turkana_monthly_model_data.csv")

# Define features and target
features = [
    "month",
    "oni",
    "dmi",
    "rainfall_lag_1",
    "rainfall_lag_2",
    "rainfall_lag_3",
    "rainfall_lag_12",
    "rainfall_rolling_3"
]

X = df[features]
y = df["rainfall_mm"]

# Chronological 80/20 split
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("TRAINING PERIOD:", df["time"].iloc[0], "to", df["time"].iloc[split_index - 1])
print("TESTING PERIOD:", df["time"].iloc[split_index], "to", df["time"].iloc[-1])
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Define models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
}

results = []

# Train and evaluate
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# Display comparison
results_df = pd.DataFrame(results).sort_values("MAE")

print("\nMONTHLY MODEL COMPARISON")
print("=" * 50)
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "data/processed/monthly_model_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
