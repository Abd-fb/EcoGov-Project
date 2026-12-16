
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from catboost import CatBoostRegressor

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. LOAD DATA
# ============================================================

project_folder = Path(__file__).resolve().parents[1]

train = pd.read_csv(project_folder / "data" / "train_data.csv")
validation = pd.read_csv(project_folder / "data" / "validation_data.csv")

print("Training observations:", len(train))
print("Validation observations:", len(validation))

# ============================================================
# 2. DEFINE FEATURES AND TARGET
# ============================================================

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

country_features = sorted([
    col for col in train.columns
    if col.startswith("Country_")
])

feature_columns = numeric_features + country_features

X_train = train[feature_columns]
X_validation = validation[feature_columns]

y_train = train["GDP_growth_next_year"]
y_validation = validation["GDP_growth_next_year"]

print("Number of features:", len(feature_columns))

# ============================================================
# 3. LOAD EXISTING XGBOOST MODEL
# ============================================================

models_folder = project_folder / "models"

existing_xgb = joblib.load(
    models_folder / "gdp_growth_xgboost.pkl"
)

# ============================================================
# 4. DEFINE ALTERNATIVE MODELS
# ============================================================

models = {

    "CatBoost": CatBoostRegressor(
        iterations=500,
        learning_rate=0.03,
        depth=4,
        l2_leaf_reg=5,
        loss_function="RMSE",
        random_seed=42,
        verbose=False,
        thread_count=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=500,
        max_features=0.8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Ridge": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ]),

    "Elastic Net": Pipeline([
        ("scaler", StandardScaler()),
        ("model", ElasticNet(
            alpha=0.01,
            l1_ratio=0.5,
            max_iter=10000,
            random_state=42
        ))
    ])
}

# ============================================================
# 5. EVALUATION FUNCTION
# ============================================================

results = []
prediction_results = []

def evaluate_model(name, predictions):

    mae = mean_absolute_error(
        y_validation, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_validation, predictions)
    )

    r2 = r2_score(
        y_validation, predictions
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    prediction_results.append(
        pd.DataFrame({
            "Country": validation["Country"],
            "Year": validation["Year"],
            "Model": name,
            "Actual": y_validation.to_numpy(),
            "Predicted": predictions,
            "Absolute_Error": np.abs(
                y_validation.to_numpy() - predictions
            )
        })
    )

    print(f"\n{name}")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))


# ============================================================
# 6. PERSISTENCE BASELINE
# ============================================================

evaluate_model(
    "Persistence",
    validation["GDP_growth"].to_numpy()
)

# ============================================================
# 7. EXISTING XGBOOST BENCHMARK
# ============================================================

xgb_predictions = existing_xgb.predict(X_validation)

evaluate_model(
    "Existing XGBoost",
    xgb_predictions
)

# ============================================================
# 8. TRAIN AND EVALUATE ALTERNATIVE MODELS
# ============================================================

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    evaluate_model(name, predictions)

# ============================================================
# 9. SAVE RESULTS UNDER NEW FILENAMES
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
)

results_path = (
    project_folder / "data" /
    "gdp_growth_model_comparison.csv"
)

results_df.to_csv(results_path, index=False)

predictions_df = pd.concat(
    prediction_results,
    ignore_index=True
)

predictions_path = (
    project_folder / "data" /
    "gdp_growth_model_comparison_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

# ============================================================
# 10. DISPLAY FINAL COMPARISON
# ============================================================

print("\n======================================")
print("GDP GROWTH MODEL COMPARISON")
print("======================================")

print(
    results_df.round(4).to_string(index=False)
)

print("\nResults saved:", results_path)
print("Predictions saved:", predictions_path)

print("\nExperiment completed successfully.")
