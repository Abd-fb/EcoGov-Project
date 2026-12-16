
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

models_folder = project_folder / "models"
data_folder = project_folder / "data"

print("Training observations:", len(train))
print("Validation observations:", len(validation))

# ============================================================
# 2. DEFINE FEATURES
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

# ============================================================
# 3. DEFINE TARGETS
# ============================================================

targets = {
    "Inflation": "Inflation_next_year",
    "Unemployment": "Unemployment_next_year"
}

all_results = []
all_predictions = []

# ============================================================
# 4. EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    variable,
    model_name,
    predictions,
    y_validation
):

    mae = mean_absolute_error(
        y_validation, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_validation, predictions)
    )

    r2 = r2_score(
        y_validation, predictions
    )

    all_results.append({
        "Variable": variable,
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    all_predictions.append(
        pd.DataFrame({
            "Country": validation["Country"],
            "Year": validation["Year"],
            "Variable": variable,
            "Model": model_name,
            "Actual": y_validation.to_numpy(),
            "Predicted": predictions,
            "Absolute_Error": np.abs(
                y_validation.to_numpy() - predictions
            )
        })
    )

    print(f"\n{model_name}")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))


# ============================================================
# 5. RUN EXPERIMENTS
# ============================================================

for variable, target in targets.items():

    print("\n" + "=" * 55)
    print(f"{variable.upper()} MODEL COMPARISON")
    print("=" * 55)

    y_train = train[target]
    y_validation = validation[target]

    # --------------------------------------------------------
    # A. PERSISTENCE BASELINE
    # --------------------------------------------------------

    evaluate_model(
        variable,
        "Persistence",
        validation[variable].to_numpy(),
        y_validation
    )

    # --------------------------------------------------------
    # B. EXISTING RANDOM FOREST
    # --------------------------------------------------------

    rf_model = joblib.load(
        models_folder / f"{variable.lower()}_random_forest.pkl"
    )

    rf_predictions = rf_model.predict(X_validation)

    evaluate_model(
        variable,
        "Existing Random Forest",
        rf_predictions,
        y_validation
    )

    # --------------------------------------------------------
    # C. EXISTING XGBOOST
    # --------------------------------------------------------

    xgb_model = joblib.load(
        models_folder / f"{variable.lower()}_xgboost.pkl"
    )

    xgb_predictions = xgb_model.predict(X_validation)

    evaluate_model(
        variable,
        "Existing XGBoost",
        xgb_predictions,
        y_validation
    )

    # --------------------------------------------------------
    # D. NEW MODELS
    # --------------------------------------------------------

    new_models = {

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

    for model_name, model in new_models.items():

        print(f"\nTraining {model_name} for {variable}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        evaluate_model(
            variable,
            model_name,
            predictions,
            y_validation
        )


# ============================================================
# 6. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by=["Variable", "MAE"],
    ascending=[True, True]
)

results_path = (
    data_folder / "inflation_unemployment_comparison.csv"
)

results_df.to_csv(results_path, index=False)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

predictions_path = (
    data_folder / "inflation_unemployment_comparison_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

for variable in targets:

    print("\n" + "=" * 55)
    print(f"FINAL {variable.upper()} COMPARISON")
    print("=" * 55)

    variable_results = results_df[
        results_df["Variable"] == variable
    ]

    print(
        variable_results[
            ["Model", "MAE", "RMSE", "R2"]
        ].round(4).to_string(index=False)
    )

print("\nResults saved:", results_path)
print("Predictions saved:", predictions_path)

print("\nExperiment completed successfully.")
