
import pandas as pd
import numpy as np
from pathlib import Path
import json

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# ============================================================
# 1. LOAD DATA
# ============================================================

project_folder = Path(__file__).resolve().parents[1]
data_folder = project_folder / "data"

train = pd.read_csv(data_folder / "train_data.csv")
validation = pd.read_csv(data_folder / "validation_data.csv")

print("\n===== DATA LOADED =====")
print("Training observations:", len(train))
print("Validation observations:", len(validation))

# ============================================================
# 2. DEFINE FEATURES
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
    col for col in train.columns
    if col.startswith("Country_")
]

feature_sets = {
    "Original_11": original_features + country_features,
    "Expanded_18": expanded_features + country_features
}

# ============================================================
# 3. CHRONOLOGICAL CROSS-VALIDATION FOLDS
# ============================================================

cv_folds = [
    (2009, 2010, 2011),
    (2011, 2012, 2013),
    (2013, 2014, 2015),
    (2015, 2016, 2017)
]

# ============================================================
# 4. MODEL CONFIGURATIONS
# ============================================================

# Each configuration is evaluated using the same time folds.

def logistic_configurations(target):

    C_values = [0.01, 0.1, 1.0, 10.0]

    if target == "Stagflation":
        class_weights = [
            "balanced",
            None,
            {0: 1, 1: 2},
            {0: 1, 1: 3}
        ]
    else:
        class_weights = [
            "balanced",
            None,
            {0: 1, 1: 1.5},
            {0: 1, 1: 2}
        ]

    configurations = []

    for C in C_values:
        for weight in class_weights:
            configurations.append({
                "C": C,
                "class_weight": weight
            })

    return configurations


def xgboost_configurations():

    configurations = []

    for depth in [2, 3]:
        for positive_weight in [1, 2, 3]:
            configurations.append({
                "n_estimators": 200,
                "max_depth": depth,
                "learning_rate": 0.03,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 2,
                "min_child_weight": 1,
                "scale_pos_weight": positive_weight
            })

    return configurations


# ============================================================
# 5. CREATE MODEL PIPELINES
# ============================================================

def create_logistic_model(config, numeric_columns):

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            ("country", "passthrough", country_features)
        ],
        remainder="drop"
    )

    model = LogisticRegression(
        C=config["C"],
        class_weight=config["class_weight"],
        max_iter=5000,
        random_state=42
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def create_xgboost_model(config):

    return XGBClassifier(
        **config,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )


# ============================================================
# 6. THRESHOLD OPTIMIZATION
# ============================================================

def find_best_threshold(y_true, probabilities):

    thresholds = np.arange(0.05, 0.951, 0.01)

    best_threshold = 0.50
    best_f1 = -1
    best_precision = -1

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if (
            f1 > best_f1 or
            (f1 == best_f1 and precision > best_precision)
        ):
            best_f1 = f1
            best_precision = precision
            best_threshold = threshold

    return best_threshold, best_f1


# ============================================================
# 7. DEFINE EXPERIMENTS
# ============================================================

experiments = [
    {
        "target": "Stagflation",
        "model": "Logistic Regression",
        "feature_set": "Original_11"
    },
    {
        "target": "Stagflation",
        "model": "Logistic Regression",
        "feature_set": "Expanded_18"
    },
    {
        "target": "Growth_Slowdown",
        "model": "Logistic Regression",
        "feature_set": "Original_11"
    },
    {
        "target": "Growth_Slowdown",
        "model": "XGBoost",
        "feature_set": "Original_11"
    }
]

# ============================================================
# 8. RUN TUNING EXPERIMENTS
# ============================================================

all_results = []
selected_results = []

for experiment in experiments:

    target = experiment["target"]
    model_name = experiment["model"]
    feature_set_name = experiment["feature_set"]

    print("\n")
    print("=" * 75)
    print("TARGET:", target)
    print("MODEL:", model_name)
    print("FEATURE SET:", feature_set_name)
    print("=" * 75)

    feature_columns = feature_sets[feature_set_name]

    if feature_set_name == "Original_11":
        numeric_columns = original_features
    else:
        numeric_columns = expanded_features

    X_all = train[feature_columns]
    y_all = train[target].astype(int)

    X_validation = validation[feature_columns]
    y_validation = validation[target].astype(int)

    if model_name == "Logistic Regression":
        configurations = logistic_configurations(target)
    else:
        configurations = xgboost_configurations()

    best_config = None
    best_cv_pr_auc = -1
    best_cv_roc_auc = -1
    best_oof_probabilities = None

    # --------------------------------------------------------
    # Evaluate every configuration
    # --------------------------------------------------------

    for config_number, config in enumerate(
        configurations, start=1
    ):

        print(
            f"\nConfiguration {config_number}/"
            f"{len(configurations)}: {config}"
        )

        oof_probabilities = np.full(
            len(train),
            np.nan
        )

        fold_pr_scores = []
        fold_roc_scores = []

        for train_end, val_start, val_end in cv_folds:

            train_mask = train["Year"] <= train_end

            validation_mask = (
                (train["Year"] >= val_start) &
                (train["Year"] <= val_end)
            )

            X_fold_train = train.loc[
                train_mask, feature_columns
            ]

            y_fold_train = train.loc[
                train_mask, target
            ].astype(int)

            X_fold_validation = train.loc[
                validation_mask, feature_columns
            ]

            y_fold_validation = train.loc[
                validation_mask, target
            ].astype(int)

            if y_fold_train.nunique() < 2:
                continue

            if model_name == "Logistic Regression":
                fold_model = create_logistic_model(
                    config,
                    numeric_columns
                )
            else:
                fold_model = create_xgboost_model(config)

            fold_model.fit(
                X_fold_train,
                y_fold_train
            )

            fold_probabilities = (
                fold_model.predict_proba(
                    X_fold_validation
                )[:, 1]
            )

            oof_probabilities[
                validation_mask
            ] = fold_probabilities

            fold_pr_scores.append(
                average_precision_score(
                    y_fold_validation,
                    fold_probabilities
                )
            )

            fold_roc_scores.append(
                roc_auc_score(
                    y_fold_validation,
                    fold_probabilities
                )
            )

        mean_pr_auc = np.mean(fold_pr_scores)
        mean_roc_auc = np.mean(fold_roc_scores)

        valid_oof = ~np.isnan(oof_probabilities)

        y_oof = y_all.loc[valid_oof]
        probabilities_oof = oof_probabilities[valid_oof]

        threshold, oof_f1 = find_best_threshold(
            y_oof,
            probabilities_oof
        )

        result = {
            "Target": target,
            "Model": model_name,
            "Feature_Set": feature_set_name,
            "Configuration": json.dumps(config),
            "CV_PR_AUC": mean_pr_auc,
            "CV_ROC_AUC": mean_roc_auc,
            "OOF_F1": oof_f1,
            "OOF_Threshold": threshold
        }

        all_results.append(result)

        print(
            f"Mean CV PR-AUC: {mean_pr_auc:.4f} | "
            f"Mean CV ROC-AUC: {mean_roc_auc:.4f} | "
            f"OOF F1: {oof_f1:.4f}"
        )

        # Primary selection criterion: mean fold PR-AUC.
        # Tie-breaker: mean fold ROC-AUC.

        if (
            mean_pr_auc > best_cv_pr_auc or
            (
                np.isclose(mean_pr_auc, best_cv_pr_auc)
                and mean_roc_auc > best_cv_roc_auc
            )
        ):

            best_cv_pr_auc = mean_pr_auc
            best_cv_roc_auc = mean_roc_auc
            best_config = config
            best_oof_probabilities = oof_probabilities.copy()

    # --------------------------------------------------------
    # Select threshold from selected configuration's OOF data
    # --------------------------------------------------------

    valid_oof = ~np.isnan(best_oof_probabilities)

    y_oof = y_all.loc[valid_oof]
    probabilities_oof = best_oof_probabilities[valid_oof]

    best_threshold, selected_oof_f1 = find_best_threshold(
        y_oof,
        probabilities_oof
    )

    # --------------------------------------------------------
    # Fit selected model on full training data
    # --------------------------------------------------------

    if model_name == "Logistic Regression":
        final_model = create_logistic_model(
            best_config,
            numeric_columns
        )
    else:
        final_model = create_xgboost_model(best_config)

    final_model.fit(X_all, y_all)

    validation_probabilities = (
        final_model.predict_proba(X_validation)[:, 1]
    )

    validation_predictions = (
        validation_probabilities >= best_threshold
    ).astype(int)

    # --------------------------------------------------------
    # Validation metrics
    # --------------------------------------------------------

    precision = precision_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_validation,
        validation_probabilities
    )

    pr_auc = average_precision_score(
        y_validation,
        validation_probabilities
    )

    matrix = confusion_matrix(
        y_validation,
        validation_predictions,
        labels=[0, 1]
    )

    selected = {
        "Target": target,
        "Model": model_name,
        "Feature_Set": feature_set_name,
        "Best_Configuration": json.dumps(best_config),
        "CV_PR_AUC": best_cv_pr_auc,
        "CV_ROC_AUC": best_cv_roc_auc,
        "OOF_F1": selected_oof_f1,
        "Threshold": best_threshold,
        "Validation_Precision": precision,
        "Validation_Recall": recall,
        "Validation_F1": f1,
        "Validation_ROC_AUC": roc_auc,
        "Validation_PR_AUC": pr_auc
    }

    selected_results.append(selected)

    print("\n===== SELECTED CONFIGURATION =====")
    print(best_config)

    print("\nOOF threshold:", round(best_threshold, 4))
    print("OOF F1:", round(selected_oof_f1, 4))

    print("\n===== VALIDATION RESULTS =====")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nConfusion Matrix:")
    print(matrix)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

all_results_df = pd.DataFrame(all_results)
selected_results_df = pd.DataFrame(selected_results)

all_results_df = all_results_df.sort_values(
    by=["Target", "Feature_Set", "Model", "CV_PR_AUC"],
    ascending=[True, True, True, False]
)

all_results_path = (
    data_folder / "classification_tuning_all_results.csv"
)

selected_results_path = (
    data_folder / "classification_tuning_selected_results.csv"
)

all_results_df.to_csv(
    all_results_path,
    index=False
)

selected_results_df.to_csv(
    selected_results_path,
    index=False
)

# ============================================================
# 10. DISPLAY FINAL SELECTED MODELS
# ============================================================

print("\n")
print("=" * 100)
print("FINAL SELECTED CLASSIFICATION MODELS")
print("=" * 100)

print(
    selected_results_df.round(4).to_string(index=False)
)

print("\n===== FILES SAVED =====")
print(all_results_path)
print(selected_results_path)

print("\n===== STAGE 4 COMPLETED =====")
