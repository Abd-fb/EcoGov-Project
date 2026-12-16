
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================
# 1. LOAD VALIDATION DATA
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

validation = pd.read_csv(
    project_folder / "data" / "validation_data.csv"
)

models_folder = project_folder / "models"
output_folder = project_folder / "data"

print("Validation observations:", len(validation))

# ==========================================
# 2. DEFINE VARIABLES
# ==========================================

variables = {
    "Inflation": "Inflation_next_year",
    "GDP_growth": "GDP_growth_next_year",
    "Unemployment": "Unemployment_next_year"
}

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
    col for col in validation.columns
    if col.startswith("Country_")
]

feature_columns = numeric_features + country_features

X_validation = validation[feature_columns]

# ==========================================
# 3. ANALYZE EACH VARIABLE
# ==========================================

country_results = []
year_results = []
prediction_results = []

for variable, target in variables.items():

    print(f"\n===== {variable.upper()} ERROR ANALYSIS =====")

    model_path = (
        models_folder /
        f"{variable.lower()}_random_forest.pkl"
    )

    model = joblib.load(model_path)

    actual = validation[target]
    predicted = model.predict(X_validation)

    # Persistence predictions
    persistence = validation[variable]

    # Calculate errors
    rf_error = actual.to_numpy() - predicted
    persistence_error = actual.to_numpy() - persistence.to_numpy()

    # ======================================
    # 4. COUNTRY-LEVEL ERROR
    # ======================================

    country_df = pd.DataFrame({
        "Country": validation["Country"],
        "Actual": actual,
        "Predicted": predicted,
        "RF_Absolute_Error": np.abs(rf_error),
        "Persistence_Absolute_Error": np.abs(persistence_error)
    })

    country_summary = (
        country_df.groupby("Country")
        .agg(
            RF_MAE=("RF_Absolute_Error", "mean"),
            Persistence_MAE=("Persistence_Absolute_Error", "mean"),
            Observations=("Actual", "count")
        )
        .reset_index()
    )

    country_summary["Variable"] = variable

    country_results.append(country_summary)

    print("\nCountries with highest Random Forest errors:")
    print(
        country_summary
        .sort_values("RF_MAE", ascending=False)
        .head(10)
        .round(3)
        .to_string(index=False)
    )

    # ======================================
    # 5. YEAR-LEVEL ERROR
    # ======================================

    year_df = pd.DataFrame({
        "Year": validation["Year"],
        "RF_Absolute_Error": np.abs(rf_error),
        "Persistence_Absolute_Error": np.abs(persistence_error)
    })

    year_summary = (
        year_df.groupby("Year")
        .agg(
            RF_MAE=("RF_Absolute_Error", "mean"),
            Persistence_MAE=("Persistence_Absolute_Error", "mean")
        )
        .reset_index()
    )

    year_summary["Variable"] = variable

    year_results.append(year_summary)

    print("\nError by year:")
    print(year_summary.round(3).to_string(index=False))

    # ======================================
    # 6. SAVE INDIVIDUAL PREDICTIONS
    # ======================================

    predictions_df = pd.DataFrame({
        "Country": validation["Country"],
        "Year": validation["Year"],
        "Variable": variable,
        "Actual": actual,
        "Random_Forest_Predicted": predicted,
        "Persistence_Predicted": persistence,
        "RF_Absolute_Error": np.abs(rf_error),
        "Persistence_Absolute_Error": np.abs(persistence_error)
    })

    prediction_results.append(predictions_df)

    print("\nLargest Random Forest prediction errors:")
    print(
        predictions_df
        .sort_values("RF_Absolute_Error", ascending=False)
        .head(5)
        .round(3)
        .to_string(index=False)
    )

# ==========================================
# 7. SAVE ALL ANALYSIS RESULTS
# ==========================================

country_final = pd.concat(country_results, ignore_index=True)
year_final = pd.concat(year_results, ignore_index=True)
predictions_final = pd.concat(prediction_results, ignore_index=True)

country_final.to_csv(
    output_folder / "regression_country_errors.csv",
    index=False
)

year_final.to_csv(
    output_folder / "regression_year_errors.csv",
    index=False
)

predictions_final.to_csv(
    output_folder / "regression_validation_predictions.csv",
    index=False
)

print("\n===== ANALYSIS COMPLETED =====")
print("Saved: regression_country_errors.csv")
print("Saved: regression_year_errors.csv")
print("Saved: regression_validation_predictions.csv")
