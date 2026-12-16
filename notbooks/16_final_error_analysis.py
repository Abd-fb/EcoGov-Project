
import pandas as pd
import numpy as np

from pathlib import Path

# ==========================================
# 1. LOAD FINAL TEST PREDICTIONS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

regression = pd.read_csv(
    DATA / "final_regression_test_predictions.csv"
)

classification = pd.read_csv(
    DATA / "final_classification_test_predictions.csv"
)

print("===== FINAL ERROR ANALYSIS =====")
print("Regression observations:", len(regression))
print("Classification observations:", len(classification))

# ==========================================
# 2. REGRESSION: CREATE ERROR VARIABLES
# ==========================================

regression_specs = {
    "Inflation": {
        "actual": "Actual_Inflation",
        "models": {
            "Persistence": "Persistence_Inflation"
        }
    },
    "GDP_growth": {
        "actual": "Actual_GDP_growth",
        "models": {
            "Persistence": "Persistence_GDP_growth",
            "XGBoost": "XGBoost_GDP_growth"
        }
    },
    "Unemployment": {
        "actual": "Actual_Unemployment",
        "models": {
            "Persistence": "Persistence_Unemployment"
        }
    }
}

country_error_rows = []
year_error_rows = []
overall_error_rows = []

for variable, specification in regression_specs.items():

    actual_col = specification["actual"]

    for model_name, prediction_col in specification["models"].items():

        actual = regression[actual_col]
        predicted = regression[prediction_col]

        absolute_error = (actual - predicted).abs()
        squared_error = (actual - predicted) ** 2

        # Overall metrics
        overall_error_rows.append({
            "Variable": variable,
            "Model": model_name,
            "Observations": len(regression),
            "MAE": absolute_error.mean(),
            "RMSE": np.sqrt(squared_error.mean()),
            "Mean_Error": (predicted - actual).mean()
        })

        # Country-level errors
        temp = pd.DataFrame({
            "Country": regression["Country"],
            "Absolute_Error": absolute_error,
            "Squared_Error": squared_error
        })

        grouped = temp.groupby("Country").agg(
            Observations=("Absolute_Error", "size"),
            MAE=("Absolute_Error", "mean"),
            MSE=("Squared_Error", "mean")
        ).reset_index()

        grouped["RMSE"] = np.sqrt(grouped["MSE"])
        grouped["Variable"] = variable
        grouped["Model"] = model_name

        country_error_rows.extend(
            grouped.drop(columns="MSE").to_dict("records")
        )

        # Year-level errors
        temp_year = pd.DataFrame({
            "Year": regression["Year"],
            "Absolute_Error": absolute_error,
            "Squared_Error": squared_error
        })

        grouped_year = temp_year.groupby("Year").agg(
            Observations=("Absolute_Error", "size"),
            MAE=("Absolute_Error", "mean"),
            MSE=("Squared_Error", "mean")
        ).reset_index()

        grouped_year["RMSE"] = np.sqrt(grouped_year["MSE"])
        grouped_year["Variable"] = variable
        grouped_year["Model"] = model_name

        year_error_rows.extend(
            grouped_year.drop(columns="MSE").to_dict("records")
        )

# Convert regression results into DataFrames

country_errors = pd.DataFrame(country_error_rows)
year_errors = pd.DataFrame(year_error_rows)
overall_errors = pd.DataFrame(overall_error_rows)

# ==========================================
# 3. DISPLAY REGRESSION RESULTS
# ==========================================

print("\n===== OVERALL REGRESSION ERRORS =====")
print(overall_errors.round(4).to_string(index=False))

print("\n===== TOP 10 COUNTRY ERRORS =====")

for variable in regression_specs:

    for model_name in regression_specs[variable]["models"]:

        subset = country_errors[
            (country_errors["Variable"] == variable) &
            (country_errors["Model"] == model_name)
        ]

        print(f"\n{variable} — {model_name}")

        print(
            subset.sort_values(
                "MAE", ascending=False
            ).head(10).round(4).to_string(index=False)
        )

print("\n===== YEAR-LEVEL REGRESSION ERRORS =====")
print(
    year_errors.sort_values(
        ["Variable", "Model", "Year"]
    ).round(4).to_string(index=False)
)

# ==========================================
# 4. CLASSIFICATION ERROR ANALYSIS
# ==========================================

classification_specs = {
    "Stagflation": {
        "actual": "Actual_Stagflation",
        "predicted": "Predicted_Stagflation"
    },
    "Growth_Slowdown": {
        "actual": "Actual_Growth_Slowdown",
        "predicted": "Predicted_Growth_Slowdown"
    }
}

classification_country_rows = []
classification_year_rows = []
classification_overall_rows = []

for task, specification in classification_specs.items():

    actual_col = specification["actual"]
    predicted_col = specification["predicted"]

    actual = classification[actual_col]
    predicted = classification[predicted_col]

    temp = classification[
        ["Country", "Year"]
    ].copy()

    temp["Actual"] = actual.to_numpy()
    temp["Predicted"] = predicted.to_numpy()

    temp["True_Positive"] = (
        (temp["Actual"] == 1) &
        (temp["Predicted"] == 1)
    ).astype(int)

    temp["False_Positive"] = (
        (temp["Actual"] == 0) &
        (temp["Predicted"] == 1)
    ).astype(int)

    temp["False_Negative"] = (
        (temp["Actual"] == 1) &
        (temp["Predicted"] == 0)
    ).astype(int)

    temp["True_Negative"] = (
        (temp["Actual"] == 0) &
        (temp["Predicted"] == 0)
    ).astype(int)

    # Country-level classification errors
    country_group = temp.groupby("Country").agg(
        Observations=("Actual", "size"),
        Actual_Positive=("Actual", "sum"),
        Predicted_Positive=("Predicted", "sum"),
        True_Positive=("True_Positive", "sum"),
        False_Positive=("False_Positive", "sum"),
        False_Negative=("False_Negative", "sum"),
        True_Negative=("True_Negative", "sum")
    ).reset_index()

    country_group["Task"] = task

    classification_country_rows.extend(
        country_group.to_dict("records")
    )

    # Year-level classification errors
    year_group = temp.groupby("Year").agg(
        Observations=("Actual", "size"),
        Actual_Positive=("Actual", "sum"),
        Predicted_Positive=("Predicted", "sum"),
        True_Positive=("True_Positive", "sum"),
        False_Positive=("False_Positive", "sum"),
        False_Negative=("False_Negative", "sum"),
        True_Negative=("True_Negative", "sum")
    ).reset_index()

    year_group["Task"] = task

    classification_year_rows.extend(
        year_group.to_dict("records")
    )

    # Overall classification error counts
    classification_overall_rows.append({
        "Task": task,
        "Observations": len(temp),
        "Actual_Positive": int(temp["Actual"].sum()),
        "Predicted_Positive": int(temp["Predicted"].sum()),
        "True_Positive": int(temp["True_Positive"].sum()),
        "False_Positive": int(temp["False_Positive"].sum()),
        "False_Negative": int(temp["False_Negative"].sum()),
        "True_Negative": int(temp["True_Negative"].sum())
    })

classification_country = pd.DataFrame(
    classification_country_rows
)

classification_year = pd.DataFrame(
    classification_year_rows
)

classification_overall = pd.DataFrame(
    classification_overall_rows
)

# ==========================================
# 5. DISPLAY CLASSIFICATION RESULTS
# ==========================================

print("\n===== OVERALL CLASSIFICATION ERRORS =====")
print(classification_overall.to_string(index=False))

print("\n===== COUNTRIES WITH MOST FALSE POSITIVES =====")

for task in classification_specs:

    subset = classification_country[
        classification_country["Task"] == task
    ]

    print(f"\n{task}")

    print(
        subset.sort_values(
            "False_Positive", ascending=False
        ).head(10).to_string(index=False)
    )

print("\n===== COUNTRIES WITH MOST FALSE NEGATIVES =====")

for task in classification_specs:

    subset = classification_country[
        classification_country["Task"] == task
    ]

    print(f"\n{task}")

    print(
        subset.sort_values(
            "False_Negative", ascending=False
        ).head(10).to_string(index=False)
    )

print("\n===== YEAR-LEVEL CLASSIFICATION ERRORS =====")
print(
    classification_year.sort_values(
        ["Task", "Year"]
    ).to_string(index=False)
)

# ==========================================
# 6. SAVE ALL ERROR ANALYSIS FILES
# ==========================================

country_errors.to_csv(
    DATA / "final_regression_country_errors.csv",
    index=False
)

year_errors.to_csv(
    DATA / "final_regression_year_errors.csv",
    index=False
)

overall_errors.to_csv(
    DATA / "final_regression_overall_errors.csv",
    index=False
)

classification_country.to_csv(
    DATA / "final_classification_country_errors.csv",
    index=False
)

classification_year.to_csv(
    DATA / "final_classification_year_errors.csv",
    index=False
)

classification_overall.to_csv(
    DATA / "final_classification_overall_errors.csv",
    index=False
)

print("\n===== FINAL ERROR ANALYSIS COMPLETED =====")
print("All six error analysis files saved in data folder.")
