
import pandas as pd
import numpy as np

from pathlib import Path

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

data_folder.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD DEVELOPMENT DATA ONLY
# ============================================================

train = pd.read_csv(data_folder / "train_data.csv")

validation = pd.read_csv(
    data_folder / "validation_data.csv"
)

development_data = pd.concat(
    [train, validation],
    ignore_index=True
)

development_data = development_data.sort_values(
    ["Country", "Year"]
).reset_index(drop=True)

print("\n===== DEVELOPMENT DATA LOADED =====")

print("Training observations:", len(train))
print("Validation observations:", len(validation))
print("Total development observations:", len(development_data))

print(
    "Development year range:",
    development_data["Year"].min(),
    "-",
    development_data["Year"].max()
)

print(
    "Countries:",
    development_data["Country"].nunique()
)


# ============================================================
# 3. DEFINE FEATURE SPECIFICATIONS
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


country_features = [
    column
    for column in development_data.columns
    if column.startswith("Country_")
]


model_specifications = [

    {
        "name": "Stagflation",
        "target": "Stagflation",
        "numeric_features": expanded_features,
        "fixed_threshold": 0.47,
        "C": 1.0
    },

    {
        "name": "Growth Slowdown",
        "target": "Growth_Slowdown",
        "numeric_features": original_features,
        "fixed_threshold": 0.30,
        "C": 1.0
    }

]


# ============================================================
# 4. VALIDATE REQUIRED FEATURES
# ============================================================

for specification in model_specifications:

    required = (
        specification["numeric_features"]
        + country_features
        + [specification["target"]]
    )

    missing = [
        column
        for column in required
        if column not in development_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns for {specification['name']}: {missing}"
        )


print("\n===== FEATURE SPECIFICATIONS =====")

print("Country features:", len(country_features))

print(
    "Stagflation features:",
    len(expanded_features) + len(country_features)
)

print(
    "Growth slowdown features:",
    len(original_features) + len(country_features)
)


# ============================================================
# 5. MODEL CREATION FUNCTION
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
# 6. THRESHOLD SELECTION FUNCTION
# ============================================================

def select_f1_threshold(
    actual,
    probabilities
):

    actual = np.asarray(actual)
    probabilities = np.asarray(probabilities)

    if len(np.unique(actual)) < 2:

        raise ValueError(
            "Threshold selection requires both target classes."
        )

    candidate_thresholds = np.unique(
        np.concatenate([
            [0.0],
            probabilities,
            [1.0]
        ])
    )

    best_threshold = 0.50
    best_f1 = -1

    for threshold in candidate_thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        current_f1 = f1_score(
            actual,
            predictions,
            zero_division=0
        )

        if current_f1 > best_f1:

            best_f1 = current_f1
            best_threshold = threshold

    return float(best_threshold)


# ============================================================
# 7. METRIC CALCULATION FUNCTION
# ============================================================

def calculate_metrics(
    actual,
    predictions,
    probabilities=None
):

    actual = np.asarray(actual)
    predictions = np.asarray(predictions)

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

    if probabilities is not None:

        probabilities = np.asarray(probabilities)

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

    else:

        roc_auc = np.nan
        pr_auc = np.nan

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
# 8. WALK-FORWARD CONFIGURATION
# ============================================================

evaluation_years = [
    2018,
    2019,
    2020,
    2021
]

# Historical years used to generate out-of-fold
# predictions for threshold selection.

first_inner_year = 2014

all_results = []
all_predictions = []
all_thresholds = []


# ============================================================
# 9. WALK-FORWARD VALIDATION
# ============================================================

for specification in model_specifications:

    model_name = specification["name"]

    target = specification["target"]

    numeric_features = specification["numeric_features"]

    fixed_threshold = specification["fixed_threshold"]

    C_value = specification["C"]

    feature_columns = (
        numeric_features + country_features
    )

    print("\n")
    print("=" * 85)
    print("WALK-FORWARD MODEL:", model_name)
    print("TARGET:", target)
    print("FEATURES:", len(feature_columns))
    print("=" * 85)


    for evaluation_year in evaluation_years:

        print("\n")
        print("-" * 75)
        print("EVALUATION YEAR:", evaluation_year)
        print("-" * 75)


        # ----------------------------------------------------
        # A. CREATE OUTER TRAINING AND EVALUATION DATA
        # ----------------------------------------------------

        outer_train = development_data[
            development_data["Year"] < evaluation_year
        ].copy()

        outer_evaluation = development_data[
            development_data["Year"] == evaluation_year
        ].copy()

        if outer_evaluation.empty:

            raise ValueError(
                f"No evaluation observations for {evaluation_year}"
            )

        X_outer_train = outer_train[feature_columns]

        y_outer_train = outer_train[target].astype(int)

        X_evaluation = outer_evaluation[feature_columns]

        y_evaluation = outer_evaluation[target].astype(int)

        if y_outer_train.nunique() < 2:

            raise ValueError(
                f"Training data for {model_name}, {evaluation_year} "
                "does not contain both target classes."
            )

        print("Training observations:", len(outer_train))

        print("Evaluation observations:", len(outer_evaluation))

        print(
            "Training years:",
            outer_train["Year"].min(),
            "-",
            outer_train["Year"].max()
        )

        print(
            "Evaluation year:",
            evaluation_year
        )


        # ----------------------------------------------------
        # B. GENERATE HISTORICAL OUT-OF-FOLD PROBABILITIES
        #    FOR THRESHOLD SELECTION
        # ----------------------------------------------------

        oof_actual = []
        oof_probabilities = []

        inner_years = [
            year
            for year in range(
                first_inner_year,
                evaluation_year
            )
        ]

        for inner_year in inner_years:

            inner_train = development_data[
                development_data["Year"] < inner_year
            ].copy()

            inner_validation = development_data[
                development_data["Year"] == inner_year
            ].copy()

            if inner_train.empty or inner_validation.empty:
                continue

            X_inner_train = inner_train[feature_columns]

            y_inner_train = inner_train[target].astype(int)

            X_inner_validation = inner_validation[feature_columns]

            y_inner_validation = inner_validation[target].astype(int)

            if y_inner_train.nunique() < 2:
                continue

            inner_model = create_logistic_model(
                numeric_features,
                C_value
            )

            inner_model.fit(
                X_inner_train,
                y_inner_train
            )

            inner_probabilities = (
                inner_model.predict_proba(
                    X_inner_validation
                )[:, 1]
            )

            oof_actual.extend(
                y_inner_validation.tolist()
            )

            oof_probabilities.extend(
                inner_probabilities.tolist()
            )


        if len(oof_actual) == 0:

            raise ValueError(
                f"No historical OOF predictions for {model_name}, "
                f"{evaluation_year}"
            )

        oof_actual = np.asarray(oof_actual)

        oof_probabilities = np.asarray(
            oof_probabilities
        )

        if len(np.unique(oof_actual)) < 2:

            raise ValueError(
                f"Historical OOF data for {model_name}, "
                f"{evaluation_year} contains only one class."
            )


        # ----------------------------------------------------
        # C. SELECT THRESHOLD USING HISTORICAL OOF DATA
        # ----------------------------------------------------

        selected_threshold = select_f1_threshold(
            oof_actual,
            oof_probabilities
        )

        print("\nHistorical OOF observations:", len(oof_actual))

        print(
            "Historical OOF positive observations:",
            int(oof_actual.sum())
        )

        print(
            "Selected threshold:",
            round(selected_threshold, 4)
        )

        print(
            "Original provisional threshold:",
            fixed_threshold
        )


        # ----------------------------------------------------
        # D. TRAIN MODEL ON ALL AVAILABLE OUTER TRAINING DATA
        # ----------------------------------------------------

        final_fold_model = create_logistic_model(
            numeric_features,
            C_value
        )

        final_fold_model.fit(
            X_outer_train,
            y_outer_train
        )


        # ----------------------------------------------------
        # E. PREDICT THE EVALUATION YEAR
        # ----------------------------------------------------

        probabilities = (
            final_fold_model.predict_proba(
                X_evaluation
            )[:, 1]
        )


        # ----------------------------------------------------
        # F. EVALUATE USING SELECTED THRESHOLD
        # ----------------------------------------------------

        selected_predictions = (
            probabilities >= selected_threshold
        ).astype(int)

        selected_metrics = calculate_metrics(
            y_evaluation,
            selected_predictions,
            probabilities
        )


        # ----------------------------------------------------
        # G. EVALUATE USING ORIGINAL PROVISIONAL THRESHOLD
        # ----------------------------------------------------

        fixed_predictions = (
            probabilities >= fixed_threshold
        ).astype(int)

        fixed_metrics = calculate_metrics(
            y_evaluation,
            fixed_predictions,
            probabilities
        )


        # ----------------------------------------------------
        # H. MAJORITY-CLASS BASELINE
        # ----------------------------------------------------

        majority_class = int(
            y_outer_train.value_counts().idxmax()
        )

        majority_predictions = np.full(
            len(y_evaluation),
            majority_class
        )

        baseline_metrics = calculate_metrics(
            y_evaluation,
            majority_predictions
        )


        # ----------------------------------------------------
        # I. DISPLAY RESULTS
        # ----------------------------------------------------

        print("\n===== SELECTED THRESHOLD PERFORMANCE =====")

        for metric, value in selected_metrics.items():

            print(
                metric + ":",
                round(value, 4)
                if pd.notna(value)
                else "N/A"
            )


        print("\n===== FIXED THRESHOLD PERFORMANCE =====")

        for metric, value in fixed_metrics.items():

            print(
                metric + ":",
                round(value, 4)
                if pd.notna(value)
                else "N/A"
            )


        print("\n===== MAJORITY BASELINE =====")

        print("Majority class:", majority_class)

        for metric, value in baseline_metrics.items():

            if metric in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1"
            ]:

                print(
                    metric + ":",
                    round(value, 4)
                )


        # ----------------------------------------------------
        # J. SAVE METRICS
        # ----------------------------------------------------

        common_information = {

            "Model": model_name,
            "Target": target,
            "Evaluation_Year": evaluation_year,

            "Training_Observations": len(outer_train),
            "Evaluation_Observations": len(outer_evaluation),

            "Selected_Threshold": selected_threshold,
            "Fixed_Threshold": fixed_threshold,

            "Training_Positive_Observations": int(
                y_outer_train.sum()
            ),

            "Evaluation_Positive_Observations": int(
                y_evaluation.sum()
            )

        }


        all_results.append({

            **common_information,

            "Threshold_Method": "Historical OOF F1",

            **selected_metrics

        })


        all_results.append({

            **common_information,

            "Threshold_Method": "Fixed provisional",

            **fixed_metrics

        })


        all_results.append({

            **common_information,

            "Threshold_Method": "Majority baseline",

            **baseline_metrics

        })


        # ----------------------------------------------------
        # K. SAVE INDIVIDUAL PREDICTIONS
        # ----------------------------------------------------

        prediction_frame = outer_evaluation[
            ["Country", "Year", target]
        ].copy()

        prediction_frame["Model"] = model_name

        prediction_frame["Predicted_Probability"] = probabilities

        prediction_frame["Selected_Threshold"] = selected_threshold

        prediction_frame["Fixed_Threshold"] = fixed_threshold

        prediction_frame["Selected_Threshold_Prediction"] = (
            selected_predictions
        )

        prediction_frame["Fixed_Threshold_Prediction"] = (
            fixed_predictions
        )

        prediction_frame["Majority_Baseline_Prediction"] = (
            majority_predictions
        )

        all_predictions.append(prediction_frame)


        # ----------------------------------------------------
        # L. SAVE THRESHOLD INFORMATION
        # ----------------------------------------------------

        all_thresholds.append({

            "Model": model_name,
            "Target": target,
            "Evaluation_Year": evaluation_year,

            "Selected_Threshold": selected_threshold,
            "Fixed_Threshold": fixed_threshold,

            "OOF_Observations": len(oof_actual),

            "OOF_Positive_Observations": int(
                oof_actual.sum()
            )

        })


# ============================================================
# 10. COMBINE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

thresholds_df = pd.DataFrame(
    all_thresholds
)


# ============================================================
# 11. SAVE WALK-FORWARD RESULTS
# ============================================================

results_path = (
    data_folder / "walk_forward_classification_results.csv"
)

predictions_path = (
    data_folder / "walk_forward_classification_predictions.csv"
)

thresholds_path = (
    data_folder / "walk_forward_thresholds.csv"
)


results_df.to_csv(
    results_path,
    index=False
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

thresholds_df.to_csv(
    thresholds_path,
    index=False
)


# ============================================================
# 12. DISPLAY YEAR-BY-YEAR RESULTS
# ============================================================

print("\n")
print("=" * 95)
print("WALK-FORWARD VALIDATION RESULTS")
print("=" * 95)

display_columns = [
    "Model",
    "Evaluation_Year",
    "Threshold_Method",
    "Selected_Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "PR_AUC"
]

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 13. POOLED WALK-FORWARD PERFORMANCE
# ============================================================

print("\n")
print("=" * 95)
print("POOLED WALK-FORWARD PERFORMANCE")
print("=" * 95)

for model_name in predictions_df["Model"].unique():

    model_predictions = predictions_df[
        predictions_df["Model"] == model_name
    ].copy()

    target = (
        "Stagflation"
        if model_name == "Stagflation"
        else "Growth_Slowdown"
    )

    actual = model_predictions[target].astype(int)

    probabilities = model_predictions[
        "Predicted_Probability"
    ]

    selected_predictions = model_predictions[
        "Selected_Threshold_Prediction"
    ]

    fixed_predictions = model_predictions[
        "Fixed_Threshold_Prediction"
    ]

    majority_predictions = model_predictions[
        "Majority_Baseline_Prediction"
    ]

    print("\n")
    print("=" * 75)
    print("MODEL:", model_name)
    print("=" * 75)

    print("Total observations:", len(actual))

    print(
        "Total positive observations:",
        int(actual.sum())
    )

    # --------------------------------------------------------
    # A. SELECTED FOLD-SPECIFIC THRESHOLDS
    # --------------------------------------------------------

    print("\n===== SELECTED FOLD-SPECIFIC THRESHOLDS =====")

    print(
        classification_report(
            actual,
            selected_predictions,
            labels=[0, 1],
            target_names=["No Event", "Event"],
            zero_division=0
        )
    )

    selected_matrix = confusion_matrix(
        actual,
        selected_predictions,
        labels=[0, 1]
    )

    print("Confusion matrix:")
    print(selected_matrix)

    selected_pooled_metrics = calculate_metrics(
        actual,
        selected_predictions,
        probabilities
    )

    for metric, value in selected_pooled_metrics.items():

        print(
            metric + ":",
            round(value, 4)
            if pd.notna(value)
            else "N/A"
        )


    # --------------------------------------------------------
    # B. FIXED PROVISIONAL THRESHOLDS
    # --------------------------------------------------------

    print("\n===== FIXED PROVISIONAL THRESHOLDS =====")

    print(
        classification_report(
            actual,
            fixed_predictions,
            labels=[0, 1],
            target_names=["No Event", "Event"],
            zero_division=0
        )
    )

    fixed_matrix = confusion_matrix(
        actual,
        fixed_predictions,
        labels=[0, 1]
    )

    print("Confusion matrix:")
    print(fixed_matrix)

    fixed_pooled_metrics = calculate_metrics(
        actual,
        fixed_predictions,
        probabilities
    )

    for metric, value in fixed_pooled_metrics.items():

        print(
            metric + ":",
            round(value, 4)
            if pd.notna(value)
            else "N/A"
        )


    # --------------------------------------------------------
    # C. MAJORITY-CLASS BASELINE
    # --------------------------------------------------------

    print("\n===== MAJORITY-CLASS BASELINE =====")

    print(
        classification_report(
            actual,
            majority_predictions,
            labels=[0, 1],
            target_names=["No Event", "Event"],
            zero_division=0
        )
    )

    majority_matrix = confusion_matrix(
        actual,
        majority_predictions,
        labels=[0, 1]
    )

    print("Confusion matrix:")
    print(majority_matrix)

    majority_pooled_metrics = calculate_metrics(
        actual,
        majority_predictions
    )

    for metric in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ]:

        print(
            metric + ":",
            round(majority_pooled_metrics[metric], 4)
        )


# ============================================================
# 14. FINAL FILE INFORMATION
# ============================================================

print("\n===== FILES SAVED =====")

print(results_path)

print(predictions_path)

print(thresholds_path)

print("\n===== WALK-FORWARD VALIDATION COMPLETED =====")
