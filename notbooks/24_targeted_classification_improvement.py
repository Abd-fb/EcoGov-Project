
import pandas as pd
import numpy as np

from pathlib import Path

from catboost import CatBoostClassifier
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

country_features = sorted([
    col for col in train.columns
    if col.startswith("Country_")
])

feature_sets = {
    "Original_11": original_features + country_features,
    "Expanded_18": expanded_features + country_features
}

experiments = {
    "Stagflation": [
        "Original_11",
        "Expanded_18"
    ],
    "Growth_Slowdown": [
        "Original_11"
    ]
}

minimum_recall = {
    "Stagflation": 0.70,
    "Growth_Slowdown": 0.70
}

# ============================================================
# 3. CHRONOLOGICAL CROSS-VALIDATION
# ============================================================

cv_folds = [
    (2009, 2010, 2011),
    (2011, 2012, 2013),
    (2013, 2014, 2015),
    (2015, 2016, 2017)
]

# ============================================================
# 4. MODEL FACTORY
# ============================================================

def create_model(model_name, y_train):

    positive = int((y_train == 1).sum())
    negative = int((y_train == 0).sum())

    if positive == 0 or negative == 0:
        raise ValueError("Training fold contains only one class.")

    class_ratio = negative / positive

    if model_name == "Weighted XGBoost":

        return XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5,
            scale_pos_weight=class_ratio,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "Balanced CatBoost":

        return CatBoostClassifier(
            iterations=500,
            depth=4,
            learning_rate=0.03,
            loss_function="Logloss",
            auto_class_weights="Balanced",
            random_seed=42,
            verbose=False,
            thread_count=-1
        )

    else:
        raise ValueError("Unknown model.")

# ============================================================
# 5. GENERATE OUT-OF-FOLD PROBABILITIES
# ============================================================

def generate_oof_predictions(
    model_name,
    feature_columns,
    target
):

    probabilities = np.full(len(train), np.nan)

    for train_end, validation_start, validation_end in cv_folds:

        train_mask = train["Year"] <= train_end

        validation_mask = (
            (train["Year"] >= validation_start) &
            (train["Year"] <= validation_end)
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

        if y_fold_train.nunique() < 2:
            continue

        model = create_model(
            model_name,
            y_fold_train
        )

        model.fit(
            X_fold_train,
            y_fold_train
        )

        fold_probabilities = model.predict_proba(
            X_fold_validation
        )[:, 1]

        probabilities[validation_mask] = fold_probabilities

        print(
            f"    Fold {validation_start}-{validation_end} completed"
        )

    return probabilities

# ============================================================
# 6. SELECT THRESHOLD WITH RECALL CONSTRAINT
# ============================================================

def select_threshold(y_true, probabilities, recall_floor):

    thresholds = np.arange(0.05, 0.951, 0.01)

    best_threshold = None
    best_precision = -1
    best_f1 = -1

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if recall < recall_floor:
            continue

        if (
            precision > best_precision or
            (
                np.isclose(precision, best_precision)
                and f1 > best_f1
            )
        ):
            best_precision = precision
            best_f1 = f1
            best_threshold = threshold

    if best_threshold is None:
        print(
            "WARNING: No threshold met the recall requirement. "
            "Using the threshold with maximum F1 instead."
        )

        best_f1 = -1

        for threshold in thresholds:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            f1 = f1_score(
                y_true,
                predictions,
                zero_division=0
            )

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

    return best_threshold

# ============================================================
# 7. EVALUATE VALIDATION PERFORMANCE
# ============================================================

def evaluate_model(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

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
        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),
        "PR_AUC": average_precision_score(
            y_true, probabilities
        ),
        "TN": matrix[0, 0],
        "FP": matrix[0, 1],
        "FN": matrix[1, 0],
        "TP": matrix[1, 1]
    }

# ============================================================
# 8. RUN EXPERIMENTS
# ============================================================

all_results = []
all_predictions = []

for target, feature_set_names in experiments.items():

    print("\n" + "=" * 65)
    print("TARGET:", target)
    print("=" * 65)

    y_validation = validation[target].astype(int)

    for feature_set_name in feature_set_names:

        feature_columns = feature_sets[feature_set_name]

        print("\nFEATURE SET:", feature_set_name)

        X_train = train[feature_columns]
        X_validation = validation[feature_columns]

        for model_name in [
            "Weighted XGBoost",
            "Balanced CatBoost"
        ]:

            print("\nMODEL:", model_name)

            # Generate training OOF probabilities

            oof_probabilities = generate_oof_predictions(
                model_name,
                feature_columns,
                target
            )

            valid_oof = ~np.isnan(oof_probabilities)

            y_oof = train.loc[
                valid_oof, target
            ].astype(int)

            probabilities_oof = oof_probabilities[valid_oof]

            if y_oof.nunique() < 2:
                raise ValueError("Insufficient OOF classes.")

            # Select threshold using training OOF only

            threshold = select_threshold(
                y_oof,
                probabilities_oof,
                minimum_recall[target]
            )

            print("Selected threshold:", round(threshold, 2))

            # Fit on complete training dataset

            y_train = train[target].astype(int)

            final_model = create_model(
                model_name,
                y_train
            )

            final_model.fit(
                X_train,
                y_train
            )

            validation_probabilities = (
                final_model.predict_proba(X_validation)[:, 1]
            )

            # Evaluate on validation

            metrics = evaluate_model(
                y_validation,
                validation_probabilities,
                threshold
            )

            print(
                "Precision:", round(metrics["Precision"], 4)
            )

            print(
                "Recall:", round(metrics["Recall"], 4)
            )

            print(
                "F1:", round(metrics["F1"], 4)
            )

            print(
                "PR-AUC:", round(metrics["PR_AUC"], 4)
            )

            print(
                "Confusion matrix:",
                [[metrics["TN"], metrics["FP"]],
                 [metrics["FN"], metrics["TP"]]]
            )

            all_results.append({
                "Target": target,
                "Feature_Set": feature_set_name,
                "Model": model_name,
                **metrics
            })

            all_predictions.append(
                pd.DataFrame({
                    "Country": validation["Country"],
                    "Year": validation["Year"],
                    "Target": target,
                    "Feature_Set": feature_set_name,
                    "Model": model_name,
                    "Actual": y_validation.to_numpy(),
                    "Probability": validation_probabilities,
                    "Predicted": (
                        validation_probabilities >= threshold
                    ).astype(int)
                })
            )

# ============================================================
# 9. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by=["Target", "F1"],
    ascending=[True, False]
)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

results_path = (
    data_folder / "targeted_classification_results.csv"
)

predictions_path = (
    data_folder / "targeted_classification_predictions.csv"
)

results_df.to_csv(results_path, index=False)

predictions_df.to_csv(
    predictions_path,
    index=False
)

# ============================================================
# 10. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 90)
print("FINAL TARGETED CLASSIFICATION COMPARISON")
print("=" * 90)

display_columns = [
    "Target",
    "Feature_Set",
    "Model",
    "Threshold",
    "Precision",
    "Recall",
    "F1",
    "PR_AUC",
    "FP",
    "FN"
]

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nResults saved:", results_path)
print("Predictions saved:", predictions_path)

print("\nExperiment completed successfully.")
