
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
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
print("Training:", train.shape)
print("Validation:", validation.shape)

# ============================================================
# 2. DEFINE FEATURES
# ============================================================

original_features = [
    "Inflation", "GDP_growth", "Unemployment",
    "Inflation_lag1", "Inflation_lag2",
    "GDP_growth_lag1", "GDP_growth_lag2",
    "Unemployment_lag1", "Unemployment_lag2",
    "Historical_inflation_avg", "Potential_growth"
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
# 3. DEFINE CHRONOLOGICAL FOLDS
# ============================================================

cv_folds = [
    (2009, 2010, 2011),
    (2011, 2012, 2013),
    (2013, 2014, 2015),
    (2015, 2016, 2017)
]

# ============================================================
# 4. DEFINE SHORTLISTED MODELS
# ============================================================

candidates = [
    {
        "name": "Stag_Original_Logistic",
        "target": "Stagflation",
        "feature_set": "Original_11",
        "model_type": "Logistic",
        "C": 1.0,
        "class_weight": "balanced",
        "scale_pos_weight": 1,
        "reference_threshold": 0.46
    },
    {
        "name": "Stag_Expanded_Logistic",
        "target": "Stagflation",
        "feature_set": "Expanded_18",
        "model_type": "Logistic",
        "C": 1.0,
        "class_weight": "balanced",
        "scale_pos_weight": 1,
        "reference_threshold": 0.47
    },
    {
        "name": "Stag_Tuned_Expanded_Logistic",
        "target": "Stagflation",
        "feature_set": "Expanded_18",
        "model_type": "Logistic",
        "C": 0.1,
        "class_weight": "balanced",
        "scale_pos_weight": 1,
        "reference_threshold": 0.53
    },
    {
        "name": "Slowdown_Original_Logistic",
        "target": "Growth_Slowdown",
        "feature_set": "Original_11",
        "model_type": "Logistic",
        "C": 1.0,
        "class_weight": "balanced",
        "scale_pos_weight": 1,
        "reference_threshold": 0.30
    },
    {
        "name": "Slowdown_Original_XGBoost",
        "target": "Growth_Slowdown",
        "feature_set": "Original_11",
        "model_type": "XGBoost",
        "C": None,
        "class_weight": None,
        "scale_pos_weight": 1,
        "reference_threshold": 0.25
    },
    {
        "name": "Slowdown_Tuned_XGBoost",
        "target": "Growth_Slowdown",
        "feature_set": "Original_11",
        "model_type": "XGBoost",
        "C": None,
        "class_weight": None,
        "scale_pos_weight": 3,
        "reference_threshold": 0.48
    }
]

# Thresholds to inspect on validation.
threshold_grid = sorted(set(
    [round(x, 2) for x in np.arange(0.10, 0.81, 0.05)]
    + [candidate["reference_threshold"] for candidate in candidates]
))

# ============================================================
# 5. MODEL CREATION
# ============================================================

def create_model(candidate, numeric_columns):

    if candidate["model_type"] == "Logistic":

        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", StandardScaler(), numeric_columns),
                ("country", "passthrough", country_features)
            ],
            remainder="drop"
        )

        model = LogisticRegression(
            C=candidate["C"],
            class_weight=candidate["class_weight"],
            max_iter=5000,
            random_state=42
        )

        return Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    return XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2,
        min_child_weight=1,
        scale_pos_weight=candidate["scale_pos_weight"],
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )


# ============================================================
# 6. METRIC FUNCTION
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    }


# ============================================================
# 7. RUN CANDIDATE MODELS
# ============================================================

threshold_results = []
model_summary = []
prediction_outputs = []

for candidate in candidates:

    name = candidate["name"]
    target = candidate["target"]
    feature_set_name = candidate["feature_set"]

    feature_columns = feature_sets[feature_set_name]

    numeric_columns = (
        original_features
        if feature_set_name == "Original_11"
        else expanded_features
    )

    print("\n")
    print("=" * 75)
    print("MODEL:", name)
    print("TARGET:", target)
    print("FEATURE SET:", feature_set_name)
    print("=" * 75)

    # --------------------------------------------------------
    # A. Generate out-of-fold training probabilities
    # --------------------------------------------------------

    oof_probabilities = np.full(len(train), np.nan)

    for train_end, val_start, val_end in cv_folds:

        train_mask = train["Year"] <= train_end

        fold_validation_mask = (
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
            fold_validation_mask, feature_columns
        ]

        if y_fold_train.nunique() < 2:
            continue

        fold_model = create_model(
            candidate,
            numeric_columns
        )

        fold_model.fit(X_fold_train, y_fold_train)

        fold_probabilities = (
            fold_model.predict_proba(
                X_fold_validation
            )[:, 1]
        )

        oof_probabilities[
            fold_validation_mask
        ] = fold_probabilities

        print(
            f"OOF fold {val_start}-{val_end} completed"
        )

    valid_oof = ~np.isnan(oof_probabilities)

    y_oof = train.loc[
        valid_oof, target
    ].astype(int)

    probabilities_oof = oof_probabilities[valid_oof]

    # Select a threshold from training OOF predictions.
    oof_threshold_scores = []

    for threshold in np.arange(0.05, 0.951, 0.01):

        metrics = calculate_metrics(
            y_oof,
            probabilities_oof,
            round(float(threshold), 2)
        )

        oof_threshold_scores.append(metrics)

    oof_threshold_df = pd.DataFrame(oof_threshold_scores)

    best_oof_row = oof_threshold_df.sort_values(
        ["F1", "Precision"],
        ascending=[False, False]
    ).iloc[0]

    oof_best_threshold = float(
        best_oof_row["Threshold"]
    )

    # --------------------------------------------------------
    # B. Fit on full training data
    # --------------------------------------------------------

    final_model = create_model(
        candidate,
        numeric_columns
    )

    X_train = train[feature_columns]
    y_train = train[target].astype(int)

    X_validation = validation[feature_columns]
    y_validation = validation[target].astype(int)

    final_model.fit(X_train, y_train)

    validation_probabilities = (
        final_model.predict_proba(X_validation)[:, 1]
    )

    roc_auc = roc_auc_score(
        y_validation,
        validation_probabilities
    )

    pr_auc = average_precision_score(
        y_validation,
        validation_probabilities
    )

    # --------------------------------------------------------
    # C. Evaluate validation across threshold grid
    # --------------------------------------------------------

    for threshold in threshold_grid:

        metrics = calculate_metrics(
            y_validation,
            validation_probabilities,
            threshold
        )

        threshold_results.append({
            "Model": name,
            "Target": target,
            "Feature_Set": feature_set_name,
            "OOF_Best_Threshold": oof_best_threshold,
            "Reference_Threshold": candidate["reference_threshold"],
            "ROC_AUC": roc_auc,
            "PR_AUC": pr_auc,
            **metrics
        })

    # --------------------------------------------------------
    # D. Record model summary at OOF threshold
    # --------------------------------------------------------

    reference_metrics = calculate_metrics(
        y_validation,
        validation_probabilities,
        candidate["reference_threshold"]
    )

    oof_threshold_metrics = calculate_metrics(
        y_validation,
        validation_probabilities,
        oof_best_threshold
    )

    model_summary.append({
        "Model": name,
        "Target": target,
        "Feature_Set": feature_set_name,
        "OOF_Best_Threshold": oof_best_threshold,
        "Reference_Threshold": candidate["reference_threshold"],
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Validation_F1_at_OOF_Threshold": oof_threshold_metrics["F1"],
        "Validation_Precision_at_OOF_Threshold": oof_threshold_metrics["Precision"],
        "Validation_Recall_at_OOF_Threshold": oof_threshold_metrics["Recall"],
        "Validation_F1_at_Reference_Threshold": reference_metrics["F1"],
        "Validation_Precision_at_Reference_Threshold": reference_metrics["Precision"],
        "Validation_Recall_at_Reference_Threshold": reference_metrics["Recall"]
    })

    # Save validation probabilities for later analysis.
    prediction_frame = validation[
        ["Country", "Year", target]
    ].copy()

    prediction_frame["Model"] = name
    prediction_frame["Predicted_Probability"] = validation_probabilities

    prediction_outputs.append(prediction_frame)

    print("\nOOF best threshold:", round(oof_best_threshold, 2))
    print("Reference threshold:", candidate["reference_threshold"])
    print("Validation ROC-AUC:", round(roc_auc, 4))
    print("Validation PR-AUC:", round(pr_auc, 4))
    print(
        "Validation F1 at OOF threshold:",
        round(oof_threshold_metrics["F1"], 4)
    )
    print(
        "Validation F1 at reference threshold:",
        round(reference_metrics["F1"], 4)
    )


# ============================================================
# 8. SAVE RESULTS
# ============================================================

threshold_df = pd.DataFrame(threshold_results)
summary_df = pd.DataFrame(model_summary)
predictions_df = pd.concat(
    prediction_outputs,
    ignore_index=True
)

threshold_path = (
    data_folder / "classification_threshold_analysis.csv"
)

summary_path = (
    data_folder / "classification_model_selection_summary.csv"
)

predictions_path = (
    data_folder / "classification_validation_probabilities.csv"
)

threshold_df.to_csv(threshold_path, index=False)
summary_df.to_csv(summary_path, index=False)
predictions_df.to_csv(predictions_path, index=False)

# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 100)
print("CLASSIFICATION MODEL SELECTION SUMMARY")
print("=" * 100)

print(summary_df.round(4).to_string(index=False))

print("\n")
print("=" * 100)
print("THRESHOLD ANALYSIS")
print("=" * 100)

for target in ["Stagflation", "Growth_Slowdown"]:

    print("\nTARGET:", target)

    target_results = threshold_df[
        threshold_df["Target"] == target
    ]

    for model_name in target_results["Model"].unique():

        model_results = target_results[
            target_results["Model"] == model_name
        ]

        print("\nMODEL:", model_name)

        print(
            model_results[
                [
                    "Threshold",
                    "Precision",
                    "Recall",
                    "F1",
                    "False_Positives",
                    "False_Negatives"
                ]
            ].round(4).to_string(index=False)
        )

print("\n===== FILES SAVED =====")
print(threshold_path)
print(summary_path)
print(predictions_path)

print("\n===== STAGE 5 COMPLETED =====")
