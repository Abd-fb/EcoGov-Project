
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ==========================================
# 1. LOAD DATA
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

train = pd.read_csv(project_folder / "data" / "train_data.csv")
validation = pd.read_csv(project_folder / "data" / "validation_data.csv")

print("Training observations:", len(train))
print("Validation observations:", len(validation))

# ==========================================
# 2. DEFINE FEATURES AND TARGET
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
y_train = train["GDP_growth_next_year"]

X_validation = validation[feature_columns]
y_validation = validation["GDP_growth_next_year"]

# ==========================================
# 3. CREATE YEAR-BASED CROSS-VALIDATION
# ==========================================

unique_years = np.sort(train["Year"].unique())

time_splitter = TimeSeriesSplit(n_splits=4)

year_splits = []

print("\n===== CROSS-VALIDATION FOLDS =====")

for fold, (train_year_idx, val_year_idx) in enumerate(
    time_splitter.split(unique_years), start=1
):

    fold_train_years = unique_years[train_year_idx]
    fold_val_years = unique_years[val_year_idx]

    train_indices = np.where(
        train["Year"].isin(fold_train_years)
    )[0]

    val_indices = np.where(
        train["Year"].isin(fold_val_years)
    )[0]

    year_splits.append((train_indices, val_indices))

    print(
        f"Fold {fold}: "
        f"Train {fold_train_years.min()}-{fold_train_years.max()}, "
        f"Validate {fold_val_years.min()}-{fold_val_years.max()}"
    )

# ==========================================
# 4. DEFINE MODEL SEARCH SPACES
# ==========================================

rf_model = RandomForestRegressor(
    random_state=42,
    n_jobs=1
)

rf_parameters = {
    "n_estimators": [200, 300, 500],
    "max_depth": [None, 5, 8, 12, 16],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4, 6],
    "max_features": [0.6, 0.8, 1.0]
}

xgb_model = XGBRegressor(
    objective="reg:squarederror",
    eval_metric="mae",
    random_state=42,
    n_jobs=1,
    verbosity=0
)

xgb_parameters = {
    "n_estimators": [200, 300, 500, 700],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4, 5],
    "min_child_weight": [1, 3, 5, 7],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "reg_lambda": [1, 3, 5, 10]
}

# ==========================================
# 5. TUNE RANDOM FOREST
# ==========================================

print("\n===== TUNING RANDOM FOREST =====")

rf_search = RandomizedSearchCV(
    estimator=rf_model,
    param_distributions=rf_parameters,
    n_iter=15,
    scoring="neg_mean_absolute_error",
    cv=year_splits,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    refit=True
)

rf_search.fit(X_train, y_train)

best_rf = rf_search.best_estimator_

print("\nBest Random Forest CV MAE:")
print(round(-rf_search.best_score_, 4))

print("\nBest Random Forest parameters:")
print(rf_search.best_params_)

# ==========================================
# 6. TUNE XGBOOST
# ==========================================

print("\n===== TUNING XGBOOST =====")

xgb_search = RandomizedSearchCV(
    estimator=xgb_model,
    param_distributions=xgb_parameters,
    n_iter=15,
    scoring="neg_mean_absolute_error",
    cv=year_splits,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    refit=True
)

xgb_search.fit(X_train, y_train)

best_xgb = xgb_search.best_estimator_

print("\nBest XGBoost CV MAE:")
print(round(-xgb_search.best_score_, 4))

print("\nBest XGBoost parameters:")
print(xgb_search.best_params_)

# ==========================================
# 7. LOAD ORIGINAL MODELS
# ==========================================

original_rf = joblib.load(
    project_folder / "models" / "gdp_growth_random_forest.pkl"
)

original_xgb = joblib.load(
    project_folder / "models" / "gdp_growth_xgboost.pkl"
)

# ==========================================
# 8. COMPARE ALL MODELS ON VALIDATION DATA
# ==========================================

models = {
    "Persistence": None,
    "Original Random Forest": original_rf,
    "Original XGBoost": original_xgb,
    "Tuned Random Forest": best_rf,
    "Tuned XGBoost": best_xgb
}

results = []

for model_name, model in models.items():

    if model_name == "Persistence":
        predictions = validation["GDP_growth"].to_numpy()
    else:
        predictions = model.predict(X_validation)

    mae = mean_absolute_error(y_validation, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_validation, predictions)
    )

    r2 = r2_score(y_validation, predictions)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

print("\n===== FINAL GDP GROWTH MODEL COMPARISON =====")
print(results_df.round(4).to_string(index=False))

# ==========================================
# 9. SAVE TUNED MODELS
# ==========================================

models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

joblib.dump(
    best_rf,
    models_folder / "gdp_growth_random_forest_tuned.pkl"
)

joblib.dump(
    best_xgb,
    models_folder / "gdp_growth_xgboost_tuned.pkl"
)

# ==========================================
# 10. SAVE RESULTS
# ==========================================

results_path = (
    project_folder / "data" /
    "gdp_growth_tuning_results.csv"
)

results_df.to_csv(results_path, index=False)

print("\nTuned models saved successfully.")
print("Results saved:", results_path)

print("\n===== STAGE 7.3 COMPLETED =====")
