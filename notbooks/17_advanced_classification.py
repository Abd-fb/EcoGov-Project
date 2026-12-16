
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# ============================================================
# 1. PROJECT PATHS AND DATA
# ============================================================

project_folder = Path(__file__).resolve().parents[1]
data_folder = project_folder / "data"

train = pd.read_csv(data_folder / "train_data.csv")
validation = pd.read_csv(data_folder / "validation_data.csv")

print("\n===== DATA LOADED =====")
print("Training shape:", train.shape)
print("Validation shape:", validation.shape)

# ============================================================
# 2. DEFINE FEATURE SETS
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

targets = [
    "Stagflation",
    "Growth_Slowdown"
]

print("\n===== FEATURE SETS =====")
print("Original numerical features:", len(original_features))
print("Expanded numerical features:", len(expanded_features))
print("Country indicators:", len(country_features))
print("Original total inputs:", len(feature_sets["Original_11"]))
print("Expanded total inputs:", len(feature_sets["Expanded_18"]))

# Validate required columns
for target in targets:
    if target not in train.columns or target not in validation.columns:
        raise ValueError(f"Target column missing: {target}")

for feature in expanded_features + country_features:
    if feature not in train.columns or feature not in validation.columns:
        raise ValueError(f"Feature column missing: {feature}")

# ============================================================
# 3. DEFINE MODEL FACTORY
# ============================================================

def create_model(model_name, numeric_columns):

    if model_name == "Logistic Regression":
        model = LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            C=1.0,
            random_state=42
        )
        scale_numeric = True

    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
        scale_numeric = False

    elif model_name == "XGBoost":
        model = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
        scale_numeric = False

    elif model_name == "SVM":
        model = SVC(
            C=1.0,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=42
        )
        scale_numeric = True

    else:
        raise ValueError("Unknown model")

    if scale_numeric:
        numeric_transformer = StandardScaler()
    else:
        numeric_transformer = "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_columns),
            ("country", "passthrough", country_features)
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


model_names = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "SVM"
]

# ============================================================
# 4. CHRONOLOGICAL CROSS-VALIDATION
# ============================================================

# Each validation fold contains two consecutive years.
# Only earlier years are used to train that fold.

cv_folds = [
    (2009, 2010, 2011),
    (2011, 2012, 2013),
    (2013, 2014, 2015),
    (2015, 2016, 2017)
]

def generate_oof_predictions(
    model_name,
    feature_columns,
    numeric_columns,
    target
):

    oof_predictions = np.full(len(train), np.nan)

    for train_end, validation_start, validation_end in cv_folds:

        train_mask = train["Year"] <= train_end

        validation_mask = (
            (train["Year"] >= validation_start) &
            (train["Year"] <= validation_end)
        )

        X_fold_train = train.loc[train_mask, feature_columns]
        y_fold_train = train.loc[train_mask, target]

        X_fold_validation = train.loc[
            validation_mask, feature_columns
        ]

        if y_fold_train.nunique() < 2:
            continue

        fold_model = create_model(
            model_name,
            numeric_columns
        )

        fold_model.fit(X_fold_train, y_fold_train)

        probabilities = fold_model.predict_proba(
            X_fold_validation
        )[:, 1]

        oof_predictions[validation_mask] = probabilities

        print(
            f"    Fold {validation_start}-{validation_end} completed"
        )

    return oof_predictions


# ============================================================
# 5. OPTIMIZE CLASSIFICATION THRESHOLD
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
# 6. EVALUATE MODEL
# ============================================================

def evaluate_model(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = {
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
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PR_AUC": average_precision_score(
            y_true, probabilities
        )
    }

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    return results, matrix


# ============================================================
# 7. RUN ALL EXPERIMENTS
# ============================================================

all_results = []
all_thresholds = []

for target in targets:

    print("\n")
    print("=" * 65)
    print("CLASSIFICATION TARGET:", target)
    print("=" * 65)

    for feature_set_name, feature_columns in feature_sets.items():

        if feature_set_name == "Original_11":
            numeric_columns = original_features
        else:
            numeric_columns = expanded_features

        print("\nFEATURE SET:", feature_set_name)
        print("-" * 50)

        for model_name in model_names:

            print("\nMODEL:", model_name)

            # ------------------------------------------------
            # A. Generate out-of-fold training probabilities
            # ------------------------------------------------

            oof_probabilities = generate_oof_predictions(
                model_name,
                feature_columns,
                numeric_columns,
                target
            )

            valid_oof = ~np.isnan(oof_probabilities)

            y_oof = train.loc[
                valid_oof, target
            ].astype(int)

            probabilities_oof = oof_probabilities[valid_oof]

            if y_oof.nunique() < 2:
                raise ValueError(
                    f"Insufficient OOF classes for {target}"
                )

            # ------------------------------------------------
            # B. Select threshold using training OOF results
            # ------------------------------------------------

            best_threshold, oof_f1 = find_best_threshold(
                y_oof,
                probabilities_oof
            )

            # ------------------------------------------------
            # C. Fit model on complete training dataset
            # ------------------------------------------------

            final_model = create_model(
                model_name,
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

            # ------------------------------------------------
            # D. Evaluate at optimized threshold
            # ------------------------------------------------

            metrics, matrix = evaluate_model(
                y_validation,
                validation_probabilities,
                best_threshold
            )

            # Also evaluate the conventional 0.50 threshold
            default_metrics, _ = evaluate_model(
                y_validation,
                validation_probabilities,
                0.50
            )

            result = {
                "Target": target,
                "Feature_Set": feature_set_name,
                "Model": model_name,
                "Threshold": best_threshold,
                "OOF_F1": oof_f1,
                "Validation_F1_at_0.50": default_metrics["F1"],
                **metrics
            }

            all_results.append(result)

            all_thresholds.append({
                "Target": target,
                "Feature_Set": feature_set_name,
                "Model": model_name,
                "Threshold": best_threshold
            })

            print(f"Best OOF threshold: {best_threshold:.2f}")
            print(f"OOF F1: {oof_f1:.4f}")
            print(
                f"Validation F1 at 0.50: "
                f"{default_metrics['F1']:.4f}"
            )
            print(
                f"Validation F1 optimized: "
                f"{metrics['F1']:.4f}"
            )
            print(
                f"Validation Precision: "
                f"{metrics['Precision']:.4f}"
            )
            print(
                f"Validation Recall: "
                f"{metrics['Recall']:.4f}"
            )
            print(
                f"Validation PR-AUC: "
                f"{metrics['PR_AUC']:.4f}"
            )
            print("Confusion Matrix:")
            print(matrix)


# ============================================================
# 8. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by=["Target", "F1", "PR_AUC"],
    ascending=[True, False, False]
)

thresholds_df = pd.DataFrame(all_thresholds)

results_path = (
    data_folder / "advanced_classification_results.csv"
)

thresholds_path = (
    data_folder / "advanced_classification_thresholds.csv"
)

results_df.to_csv(results_path, index=False)
thresholds_df.to_csv(thresholds_path, index=False)

# ============================================================
# 9. DISPLAY FINAL COMPARISON
# ============================================================

print("\n")
print("=" * 90)
print("FINAL ADVANCED CLASSIFICATION COMPARISON")
print("=" * 90)

display_columns = [
    "Target",
    "Feature_Set",
    "Model",
    "Threshold",
    "OOF_F1",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "PR_AUC"
]

print(
    results_df[display_columns].round(4).to_string(index=False)
)

print("\n===== FILES SAVED =====")
print(results_path)
print(thresholds_path)

print("\n===== STAGE 3 EXPERIMENT COMPLETED =====")
