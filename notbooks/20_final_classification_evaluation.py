
import pandas as pd
import numpy as np
import json
import joblib
import shutil

from pathlib import Path
from datetime import datetime

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[1]

data_folder = project_folder / "data"
models_folder = project_folder / "models"

models_folder.mkdir(exist_ok=True)

backup_folder = models_folder / "evaluation_backups"
backup_folder.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD DATASETS
# ============================================================

train = pd.read_csv(data_folder / "train_data.csv")
validation = pd.read_csv(data_folder / "validation_data.csv")
test = pd.read_csv(data_folder / "test_data.csv")

development_data = pd.concat(
    [train, validation],
    ignore_index=True
)

development_data = development_data.sort_values(
    ["Country", "Year"]
).reset_index(drop=True)

test = test.sort_values(
    ["Country", "Year"]
).reset_index(drop=True)


print("\n===== DATA LOADED =====")

print("Original training:", train.shape)
print("Validation:", validation.shape)
print("Combined development:", development_data.shape)
print("Untouched test:", test.shape)

print(
    "\nDevelopment years:",
    development_data["Year"].min(),
    "-",
    development_data["Year"].max()
)

print(
    "Test years:",
    test["Year"].min(),
    "-",
    test["Year"].max()
)


# ============================================================
# 3. VALIDATE CHRONOLOGICAL SPLIT
# ============================================================

development_years = set(
    development_data["Year"].unique()
)

test_years = set(
    test["Year"].unique()
)

overlapping_years = (
    development_years.intersection(test_years)
)

if overlapping_years:

    raise ValueError(
        f"Development and test years overlap: {overlapping_years}"
    )

if test["Year"].min() < 2022 or test["Year"].max() > 2024:

    raise ValueError(
        "Test dataset must contain observations from 2022 to 2024 only."
    )

if development_data["Year"].max() != 2021:

    raise ValueError(
        "Development dataset should end in 2021."
    )

if development_data.duplicated(
    ["Country", "Year"]
).any():

    raise ValueError(
        "Duplicate country-year observations in development data."
    )

if test.duplicated(
    ["Country", "Year"]
).any():

    raise ValueError(
        "Duplicate country-year observations in test data."
    )

print("\nChronological split verified.")
print("No overlapping development and test years.")
print("Test period remains 2022–2024.")


# ============================================================
# 4. DEFINE FEATURE SETS
# ============================================================

original_features = [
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


expanded_features = original_features + [
    "Inflation_volatility",
    "Inflation_acceleration",

    "GDP_growth_avg_3yr",
    "GDP_growth_volatility",
    "GDP_growth_change",

    "Unemployment_change",
    "Unemployment_avg_3yr"
]


# Identify country dummy columns from development data.

country_features = sorted([
    col
    for col in development_data.columns
    if col.startswith("Country_")
])


# Verify that test has exactly the same country features.

test_country_features = sorted([
    col
    for col in test.columns
    if col.startswith("Country_")
])


if country_features != test_country_features:

    raise ValueError(
        "Country dummy columns differ between development and test data.\n"
        f"Development country columns: {country_features}\n"
        f"Test country columns: {test_country_features}"
    )


# Check required feature columns.

required_features = (
    original_features
    + expanded_features
    + country_features
)

missing_development = [
    col
    for col in required_features
    if col not in development_data.columns
]

missing_test = [
    col
    for col in required_features
    if col not in test.columns
]

if missing_development or missing_test:

    raise ValueError(
        "Missing feature columns.\n"
        f"Development missing: {missing_development}\n"
        f"Test missing: {missing_test}"
    )


print("\n===== FEATURE INFORMATION =====")

print("Original numeric features:", len(original_features))
print("Expanded numeric features:", len(expanded_features))
print("Country dummy features:", len(country_features))

print(
    "Original total features:",
    len(original_features) + len(country_features)
)

print(
    "Expanded total features:",
    len(expanded_features) + len(country_features)
)


# ============================================================
# 5. DEFINE FINAL MODEL SPECIFICATIONS
# ============================================================

final_models = [

    {
        "name": "Stagflation",

        "filename": "final_stagflation_logistic.pkl",

        "target": "Stagflation",

        "numeric_features": expanded_features,

        "feature_set": "Expanded_18",

        "threshold": 0.47,

        "C": 1.0
    },

    {
        "name": "Growth Slowdown",

        "filename": "final_growth_slowdown_logistic.pkl",

        "target": "Growth_Slowdown",

        "numeric_features": original_features,

        "feature_set": "Original_11",

        "threshold": 0.30,

        "C": 1.0
    }

]


# Verify target columns.

for specification in final_models:

    target = specification["target"]

    if target not in development_data.columns:

        raise ValueError(
            f"Target {target} missing from development data."
        )

    if target not in test.columns:

        raise ValueError(
            f"Target {target} missing from test data."
        )


# ============================================================
# 6. CHECK MISSING VALUES
# ============================================================

for specification in final_models:

    required_columns = (
        specification["numeric_features"]
        + country_features
        + [specification["target"]]
    )

    development_missing = (
        development_data[required_columns]
        .isnull()
        .sum()
        .sum()
    )

    test_missing = (
        test[required_columns]
        .isnull()
        .sum()
        .sum()
    )

    if development_missing > 0 or test_missing > 0:

        raise ValueError(
            f"Missing values found for {specification['name']}.\n"
            f"Development missing values: {development_missing}\n"
            f"Test missing values: {test_missing}"
        )


print("\nNo missing values in required model inputs or targets.")


# ============================================================
# 7. BACK UP EXISTING FINAL ARTIFACTS
# ============================================================

files_to_backup = [

    models_folder / "final_stagflation_logistic.pkl",

    models_folder / "final_growth_slowdown_logistic.pkl",

    models_folder / "final_classification_thresholds.json",

    data_folder / "final_classification_test_results.csv",

    data_folder / "final_classification_test_predictions.csv"

]

existing_files = [
    path
    for path in files_to_backup
    if path.exists()
]

if existing_files:

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    current_backup_folder = (
        backup_folder / timestamp
    )

    current_backup_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n===== BACKING UP EXISTING FILES =====")

    for source_path in existing_files:

        destination_path = (
            current_backup_folder / source_path.name
        )

        shutil.copy2(
            source_path,
            destination_path
        )

        print("Backed up:", source_path.name)

    print("Backup location:", current_backup_folder)

else:

    print("\nNo existing final artifacts require backup.")


# ============================================================
# 8. MODEL CREATION FUNCTION
# ============================================================

def create_logistic_model(
    numeric_features,
    C_value
):

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "numeric",
                StandardScaler(),
                numeric_features
            ),

            (
                "country",
                "passthrough",
                country_features
            )

        ],

        remainder="drop"
    )


    logistic = LogisticRegression(

        C=C_value,

        class_weight="balanced",

        max_iter=5000,

        random_state=42

    )


    pipeline = Pipeline([

        ("preprocessor", preprocessor),

        ("model", logistic)

    ])


    return pipeline


# ============================================================
# 9. METRIC CALCULATION FUNCTION
# ============================================================

def calculate_metrics(
    actual,
    predictions,
    probabilities
):

    accuracy = accuracy_score(
        actual,
        predictions
    )

    precision = precision_score(
        actual,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predictions,
        zero_division=0
    )


    if len(np.unique(actual)) == 2:

        roc_auc = roc_auc_score(
            actual,
            probabilities
        )

    else:

        roc_auc = np.nan


    pr_auc = average_precision_score(
        actual,
        probabilities
    )


    matrix = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()


    return {

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1": f1,

        "ROC_AUC": roc_auc,

        "PR_AUC": pr_auc,

        "True_Negatives": tn,

        "False_Positives": fp,

        "False_Negatives": fn,

        "True_Positives": tp

    }


# ============================================================
# 10. TRAIN AND EVALUATE FINAL MODELS
# ============================================================

summary_results = []

all_predictions = []

threshold_information = {}


for specification in final_models:

    model_name = specification["name"]

    filename = specification["filename"]

    target = specification["target"]

    numeric_features = specification["numeric_features"]

    threshold = specification["threshold"]

    C_value = specification["C"]

    feature_set = specification["feature_set"]


    feature_columns = (
        numeric_features + country_features
    )


    print("\n")

    print("=" * 80)

    print("FINAL MODEL:", model_name)

    print("TARGET:", target)

    print("FEATURE SET:", feature_set)

    print("TOTAL FEATURES:", len(feature_columns))

    print("C:", C_value)

    print("THRESHOLD:", threshold)

    print("=" * 80)


    # --------------------------------------------------------
    # A. PREPARE DEVELOPMENT AND TEST DATA
    # --------------------------------------------------------

    X_development = development_data[
        feature_columns
    ]

    y_development = development_data[
        target
    ].astype(int)

    X_test = test[
        feature_columns
    ]

    y_test = test[
        target
    ].astype(int)


    print("\nDevelopment observations:", len(X_development))

    print("Test observations:", len(X_test))


    print("\nDevelopment class distribution:")

    print(
        y_development.value_counts().sort_index()
    )


    print("\nTest class distribution:")

    print(
        y_test.value_counts().sort_index()
    )


    if y_development.nunique() < 2:

        raise ValueError(
            f"Development data for {model_name} "
            "does not contain both target classes."
        )


    # --------------------------------------------------------
    # B. TRAIN FINAL MODEL
    # --------------------------------------------------------

    model = create_logistic_model(
        numeric_features,
        C_value
    )


    model.fit(
        X_development,
        y_development
    )


    print("\nFinal model training completed.")


    # --------------------------------------------------------
    # C. PREDICT ON UNTOUCHED TEST DATA
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_test
    )[:, 1]


    predictions = (
        probabilities >= threshold
    ).astype(int)


    # --------------------------------------------------------
    # D. MAJORITY-CLASS BASELINE
    # --------------------------------------------------------

    majority_class = int(
        y_development.value_counts().idxmax()
    )


    majority_predictions = np.full(
        len(y_test),
        majority_class
    )


    # --------------------------------------------------------
    # E. CALCULATE MODEL METRICS
    # --------------------------------------------------------

    model_metrics = calculate_metrics(
        y_test,
        predictions,
        probabilities
    )


    baseline_metrics = calculate_metrics(
        y_test,
        majority_predictions,
        majority_predictions.astype(float)
    )


    # --------------------------------------------------------
    # F. DISPLAY MODEL RESULTS
    # --------------------------------------------------------

    print("\n===== FINAL TEST PERFORMANCE =====")


    for metric, value in model_metrics.items():

        print(

            metric + ":",

            round(value, 4)
            if pd.notna(value)
            else "N/A"

        )


    print("\n===== CONFUSION MATRIX =====")

    model_matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print(model_matrix)


    print("\n===== CLASSIFICATION REPORT =====")

    print(

        classification_report(

            y_test,

            predictions,

            labels=[0, 1],

            target_names=["No Event", "Event"],

            zero_division=0

        )

    )


    # --------------------------------------------------------
    # G. DISPLAY BASELINE RESULTS
    # --------------------------------------------------------

    print("\n===== MAJORITY-CLASS BASELINE =====")

    print("Majority class:", majority_class)


    for metric in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ]:

        print(

            metric + ":",

            round(
                baseline_metrics[metric],
                4
            )

        )


    print("\nBaseline confusion matrix:")

    print(
        confusion_matrix(
            y_test,
            majority_predictions,
            labels=[0, 1]
        )
    )


    # --------------------------------------------------------
    # H. STORE SUMMARY RESULTS
    # --------------------------------------------------------

    summary_results.append({

        "Model": model_name,

        "Target": target,

        "Feature_Set": feature_set,

        "Threshold": threshold,

        "C": C_value,

        "Training_Observations": len(X_development),

        "Test_Observations": len(X_test),

        "Features": len(feature_columns),

        **model_metrics

    })


    summary_results.append({

        "Model": model_name,

        "Target": target,

        "Feature_Set": feature_set,

        "Threshold": "Majority baseline",

        "C": "N/A",

        "Training_Observations": len(X_development),

        "Test_Observations": len(X_test),

        "Features": 0,

        **baseline_metrics

    })


    # --------------------------------------------------------
    # I. SAVE TEST PREDICTIONS
    # --------------------------------------------------------

    prediction_frame = test[
        ["Country", "Year", target]
    ].copy()


    prediction_frame["Predicted_Probability"] = probabilities

    prediction_frame["Predicted_Class"] = predictions

    prediction_frame["Threshold"] = threshold

    prediction_frame["Majority_Baseline_Prediction"] = (
        majority_predictions
    )

    prediction_frame["Model"] = model_name


    all_predictions.append(
        prediction_frame
    )


    # --------------------------------------------------------
    # J. SAVE FINAL MODEL
    # --------------------------------------------------------

    model_path = (
        models_folder / filename
    )


    joblib.dump(
        model,
        model_path
    )


    print("\nFinal model saved:")

    print(model_path)


    # --------------------------------------------------------
    # K. STORE THRESHOLD INFORMATION
    # --------------------------------------------------------

    threshold_information[target] = {

        "model": "Logistic Regression",

        "threshold": threshold,

        "features": feature_set,

        "numeric_feature_count": len(numeric_features),

        "country_dummy_count": len(country_features),

        "total_feature_count": len(feature_columns),

        "C": C_value,

        "class_weight": "balanced",

        "training_period": "2004-2021",

        "test_period": "2022-2024"

    }


# ============================================================
# 11. SAVE FINAL RESULTS
# ============================================================

summary_df = pd.DataFrame(
    summary_results
)


predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)


summary_path = (
    data_folder / "final_classification_test_results.csv"
)


predictions_path = (
    data_folder / "final_classification_test_predictions.csv"
)


threshold_path = (
    models_folder / "final_classification_thresholds.json"
)


summary_df.to_csv(
    summary_path,
    index=False
)


predictions_df.to_csv(
    predictions_path,
    index=False
)


with open(
    threshold_path,
    "w"
) as file:

    json.dump(
        threshold_information,
        file,
        indent=4
    )


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n")

print("=" * 100)

print("FINAL CLASSIFICATION TEST RESULTS")

print("=" * 100)


display_columns = [

    "Model",

    "Threshold",

    "Accuracy",

    "Precision",

    "Recall",

    "F1",

    "ROC_AUC",

    "PR_AUC"

]


print(

    summary_df[display_columns]
    .round(4)
    .to_string(index=False)

)


print("\n===== FILES SAVED =====")

print(summary_path)

print(predictions_path)

print(threshold_path)


print("\n===== FINAL CLASSIFICATION EVALUATION COMPLETED =====")
