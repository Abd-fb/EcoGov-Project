
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. LOAD DATA
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

train = pd.read_csv(project_folder / "data" / "train_data.csv")
validation = pd.read_csv(project_folder / "data" / "validation_data.csv")

print("Training observations:", len(train))
print("Validation observations:", len(validation))

# ==========================================
# 2. DEFINE FEATURES AND TARGETS
# ==========================================

numeric_features = [
    "Inflation",
    "GDP_growth",
    "Unemployment",
    "Inflation_lag1",
    "Inflation_lag2",
    "GDP_growth_lag1",
    "GDP_growth_lag2",
    "Unemployment_lag1",
    "Unemployment_lag2",
    "Historical_inflation_avg",
    "Potential_growth"
]

country_features = [
    col for col in train.columns
    if col.startswith("Country_")
]

feature_columns = numeric_features + country_features

targets = {
    "Inflation": "Inflation_next_year",
    "GDP_growth": "GDP_growth_next_year",
    "Unemployment": "Unemployment_next_year"
}

X_train = train[feature_columns]
X_validation = validation[feature_columns]

# ==========================================
# 3. CREATE MODEL STORAGE
# ==========================================

models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

results = []

# ==========================================
# 4. TRAIN AND EVALUATE EACH MODEL
# ==========================================

for variable, target in targets.items():

    print(f"\n===== {variable.upper()} FORECAST =====")

    y_train = train[target]
    y_validation = validation[target]

    # Persistence baseline:
    # Next year's value = current year's value

    baseline_predictions = validation[variable]

    baseline_mae = mean_absolute_error(
        y_validation,
        baseline_predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_validation, baseline_predictions)
    )

    baseline_r2 = r2_score(
        y_validation,
        baseline_predictions
    )

    print("\nPersistence Baseline:")
    print("MAE:", round(baseline_mae, 4))
    print("RMSE:", round(baseline_rmse, 4))
    print("R2:", round(baseline_r2, 4))

    # Random Forest model

    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    model_mae = mean_absolute_error(
        y_validation,
        predictions
    )

    model_rmse = np.sqrt(
        mean_squared_error(y_validation, predictions)
    )

    model_r2 = r2_score(
        y_validation,
        predictions
    )

    print("\nRandom Forest:")
    print("MAE:", round(model_mae, 4))
    print("RMSE:", round(model_rmse, 4))
    print("R2:", round(model_r2, 4))

    # Save model

    model_path = models_folder / f"{variable.lower()}_random_forest.pkl"

    joblib.dump(model, model_path)

    print("Model saved:", model_path)

    # Store results

    results.append({
        "Variable": variable,
        "Model": "Persistence",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2": baseline_r2
    })

    results.append({
        "Variable": variable,
        "Model": "Random Forest",
        "MAE": model_mae,
        "RMSE": model_rmse,
        "R2": model_r2
    })

# ==========================================
# 5. SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_path = project_folder / "data" / "regression_baseline_results.csv"

results_df.to_csv(results_path, index=False)

print("\n===== FINAL MODEL COMPARISON =====")
print(results_df.to_string(index=False))

print("\nResults saved:", results_path)
print("\n===== STAGE 7 COMPLETED =====")
