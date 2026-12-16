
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
y_train = train["Stagflation"]

X_validation = validation[feature_columns]
y_validation = validation["Stagflation"]

# ==========================================
# 3. DEFINE MODEL
# ==========================================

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

def create_model():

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

# ==========================================
# 4. GENERATE CHRONOLOGICAL OOF PREDICTIONS
# ==========================================

years = np.sort(train["Year"].unique())

time_split = TimeSeriesSplit(n_splits=4)

oof_probabilities = np.full(len(train), np.nan)

print("===== CHRONOLOGICAL TRAINING FOLDS =====")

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

    fold_model = create_model()

    fold_model.fit(X_fold_train, y_fold_train)

    fold_probabilities = fold_model.predict_proba(
        X_fold_valid
    )[:, 1]

    oof_probabilities[
        fold_valid_idx.to_numpy()
    ] = fold_probabilities

    print(
        f"Fold {fold}: "
        f"Train {fold_train_years[0]}-{fold_train_years[-1]}, "
        f"Validation {fold_valid_years[0]}-{fold_valid_years[-1]}"
    )

# Keep only observations with out-of-fold predictions

oof_mask = ~np.isnan(oof_probabilities)

oof_actual = y_train.iloc[
    np.where(oof_mask)[0]
].to_numpy()

oof_scores = oof_probabilities[oof_mask]

print("\nOOF observations:", len(oof_actual))
print("OOF positive cases:", int(oof_actual.sum()))

# ==========================================
# 5. SELECT THRESHOLD USING OOF F1
# ==========================================

precision_values, recall_values, thresholds = (
    precision_recall_curve(oof_actual, oof_scores)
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

print("\n===== THRESHOLD SELECTION =====")
print("Selected threshold:", round(best_threshold, 4))
print("OOF Precision:", round(precision_values[best_index], 4))
print("OOF Recall:", round(recall_values[best_index], 4))
print("OOF F1-score:", round(f1_values[best_index], 4))

# ==========================================
# 6. TRAIN FINAL MODEL ON ALL TRAINING DATA
# ==========================================

final_model = create_model()

final_model.fit(X_train, y_train)

# ==========================================
# 7. EVALUATE ON VALIDATION DATA
# ==========================================

validation_probabilities = final_model.predict_proba(
    X_validation
)[:, 1]

validation_predictions = (
    validation_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(
    y_validation, validation_predictions
)

precision = precision_score(
    y_validation, validation_predictions, zero_division=0
)

recall = recall_score(
    y_validation, validation_predictions, zero_division=0
)

f1 = f1_score(
    y_validation, validation_predictions, zero_division=0
)

roc_auc = roc_auc_score(
    y_validation, validation_probabilities
)

pr_auc = average_precision_score(
    y_validation, validation_probabilities
)

print("\n===== THRESHOLD-TUNED VALIDATION RESULTS =====")

print("Threshold:", round(best_threshold, 4))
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
        validation_predictions,
        labels=[0, 1]
    )
)

print(
    "\nPredicted positive cases:",
    int(validation_predictions.sum())
)

# ==========================================
# 8. SAVE MODEL AND THRESHOLD
# ==========================================

models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

joblib.dump(
    final_model,
    models_folder / "logistic_regression_stagflation_tuned.pkl"
)

with open(
    models_folder / "stagflation_selected_threshold.txt",
    "w"
) as file:
    file.write(str(best_threshold))

# ==========================================
# 9. SAVE VALIDATION PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "Country": validation["Country"],
    "Year": validation["Year"],
    "Actual_Stagflation": y_validation,
    "Predicted_Stagflation": validation_predictions,
    "Stagflation_Probability": validation_probabilities
})

prediction_df.to_csv(
    project_folder / "data" /
    "stagflation_threshold_tuned_validation_predictions.csv",
    index=False
)

print("\nModel and threshold saved.")
print("Validation predictions saved.")

print("\n===== THRESHOLD TUNING COMPLETED =====")
