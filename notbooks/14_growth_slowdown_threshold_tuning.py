
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
)

# ==========================================
# 1. LOAD DATA
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

train = pd.read_csv(project_folder / "data" / "train_data.csv")
validation = pd.read_csv(
    project_folder / "data" / "validation_data.csv"
)

# ==========================================
# 2. DEFINE FEATURES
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

y_train = train["Growth_Slowdown"]
y_validation = validation["Growth_Slowdown"]

# ==========================================
# 3. DEFINE MODEL BUILDERS
# ==========================================

def create_logistic_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric_features
            ),
            ("country", "passthrough", country_features)
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            )
        )
    ])


def create_random_forest():

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )


model_builders = {
    "Logistic Regression": create_logistic_model,
    "Random Forest": create_random_forest
}

# ==========================================
# 4. CHRONOLOGICAL OOF PREDICTIONS
# ==========================================

years = np.sort(train["Year"].unique())

time_split = TimeSeriesSplit(n_splits=4)

oof_results = {}

print("===== CHRONOLOGICAL TRAINING FOLDS =====")

for name, builder in model_builders.items():

    print(f"\nTraining: {name}")

    oof_probabilities = np.full(len(train), np.nan)

    for fold, (train_year_idx, valid_year_idx) in enumerate(
        time_split.split(years), start=1
    ):

        fold_train_years = years[train_year_idx]
        fold_valid_years = years[valid_year_idx]

        fold_train_idx = train.index[
            train["Year"].isin(fold_train_years)
        ]

        fold_valid_idx = train.index[
            train["Year"].isin(fold_valid_years)
        ]

        X_fold_train = X_train.loc[fold_train_idx]
        y_fold_train = y_train.loc[fold_train_idx]

        X_fold_valid = X_train.loc[fold_valid_idx]

        model = builder()

        model.fit(X_fold_train, y_fold_train)

        probabilities = model.predict_proba(
            X_fold_valid
        )[:, 1]

        oof_probabilities[
            fold_valid_idx.to_numpy()
        ] = probabilities

        print(
            f"Fold {fold}: "
            f"Train {fold_train_years[0]}-{fold_train_years[-1]}, "
            f"Validation {fold_valid_years[0]}-{fold_valid_years[-1]}"
        )

    oof_mask = ~np.isnan(oof_probabilities)

    oof_actual = y_train.iloc[
        np.where(oof_mask)[0]
    ].to_numpy()

    oof_scores = oof_probabilities[oof_mask]

    oof_results[name] = (oof_actual, oof_scores)

    print("OOF observations:", len(oof_actual))
    print("OOF positive cases:", int(oof_actual.sum()))

# ==========================================
# 5. SELECT THRESHOLDS USING OOF F1
# ==========================================

selected_thresholds = {}

print("\n===== OOF THRESHOLD SELECTION =====")

for name, (actual, scores) in oof_results.items():

    precision_values, recall_values, thresholds = (
        precision_recall_curve(actual, scores)
    )

    f1_values = (
        2 * precision_values[:-1] * recall_values[:-1]
        /
        (
            precision_values[:-1] + recall_values[:-1] + 1e-10
        )
    )

    best_index = np.argmax(f1_values)

    best_threshold = thresholds[best_index]

    selected_thresholds[name] = best_threshold

    print(f"\n{name}")
    print("Selected threshold:", round(best_threshold, 4))
    print("OOF Precision:", round(precision_values[best_index], 4))
    print("OOF Recall:", round(recall_values[best_index], 4))
    print("OOF F1-score:", round(f1_values[best_index], 4))

# ==========================================
# 6. TRAIN FINAL MODELS AND VALIDATE
# ==========================================

results = []

models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

for name, builder in model_builders.items():

    print(f"\n===== {name.upper()} VALIDATION =====")

    model = builder()

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    threshold = selected_thresholds[name]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(y_validation, predictions)
    precision = precision_score(
        y_validation, predictions, zero_division=0
    )
    recall = recall_score(
        y_validation, predictions, zero_division=0
    )
    f1 = f1_score(
        y_validation, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_validation, probabilities)
    pr_auc = average_precision_score(
        y_validation, probabilities
    )

    print("Selected threshold:", round(threshold, 4))
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        )
    )

    print("Predicted positive cases:", int(predictions.sum()))

    results.append({
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc
    })

    safe_name = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        models_folder / f"{safe_name}_growth_slowdown_tuned.pkl"
    )

    with open(
        models_folder / f"{safe_name}_growth_slowdown_threshold.txt",
        "w"
    ) as file:
        file.write(str(threshold))

    prediction_df = pd.DataFrame({
        "Country": validation["Country"],
        "Year": validation["Year"],
        "Actual_Growth_Slowdown": y_validation,
        "Predicted_Growth_Slowdown": predictions,
        "Growth_Slowdown_Probability": probabilities
    })

    prediction_df.to_csv(
        project_folder / "data" /
        f"{safe_name}_growth_slowdown_tuned_predictions.csv",
        index=False
    )

# ==========================================
# 7. SAVE COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n===== THRESHOLD-TUNED MODEL COMPARISON =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    project_folder / "data" /
    "growth_slowdown_threshold_tuning_results.csv",
    index=False
)

print("\nModels, thresholds and predictions saved.")
print("\n===== THRESHOLD TUNING COMPLETED =====")
