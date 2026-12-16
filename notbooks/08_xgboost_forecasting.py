
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. LOAD TRAINING AND VALIDATION DATA
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

train = pd.read_csv(
    project_folder / "data" / "train_data.csv"
)

validation = pd.read_csv(
    project_folder / "data" / "validation_data.csv"
)

print("Training observations:", len(train))
print("Validation observations:", len(validation))

# ==========================================
# 2. DEFINE INPUT FEATURES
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

X_train = train[feature_columns]
X_validation = validation[feature_columns]

# ==========================================
# 3. DEFINE FORECASTING TARGETS
# ==========================================

targets = {
    "Inflation": "Inflation_next_year",
    "GDP_growth": "GDP_growth_next_year",
    "Unemployment": "Unemployment_next_year"
}

# ==========================================
# 4. CREATE MODEL STORAGE
# ==========================================

models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

results = []

# ==========================================
# 5. TRAIN XGBOOST FOR EACH VARIABLE
# ==========================================

for variable, target in targets.items():

    print(f"\n===== {variable.upper()} XGBOOST =====")

    y_train = train[target]
    y_validation = validation[target]

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="mae",
        reg_lambda=5,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    # ======================================
    # 6. EVALUATE MODEL
    # ======================================

    mae = mean_absolute_error(
        y_validation,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_validation, predictions)
    )

    r2 = r2_score(
        y_validation,
        predictions
    )

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

    # ======================================
    # 7. SAVE TRAINED MODEL
    # ======================================

    model_path = (
        models_folder /
        f"{variable.lower()}_xgboost.pkl"
    )

    joblib.dump(model, model_path)

    print("Model saved:", model_path)

    # ======================================
    # 8. SAVE PREDICTIONS
    # ======================================

    prediction_df = pd.DataFrame({
        "Country": validation["Country"],
        "Year": validation["Year"],
        "Variable": variable,
        "Actual": y_validation,
        "XGBoost_Predicted": predictions,
        "Absolute_Error": np.abs(
            y_validation.to_numpy() - predictions
        )
    })

    prediction_df.to_csv(
        project_folder / "data" /
        f"{variable.lower()}_xgboost_predictions.csv",
        index=False
    )

    results.append({
        "Variable": variable,
        "Model": "XGBoost",
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# ==========================================
# 9. SAVE XGBOOST RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_path = (
    project_folder / "data" /
    "xgboost_forecasting_results.csv"
)

results_df.to_csv(results_path, index=False)

print("\n===== XGBOOST RESULTS =====")
print(results_df.to_string(index=False))

print("\nResults saved:", results_path)
print("\n===== XGBOOST FORECASTING COMPLETED =====")
