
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
    mean_absolute_error,
    mean_squared_error,
    r2_score,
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

ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(ROOT / "data" / "train_data.csv")
test = pd.read_csv(ROOT / "data" / "test_data.csv")

print("===== FINAL TEST DATA =====")
print("Training observations:", len(train))
print("Test observations:", len(test))
print("Test years:", sorted(test["Year"].unique()))
print("Test countries:", test["Country"].nunique())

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
X_test = test[feature_columns]

# ==========================================
# 3. CLASSIFICATION MODEL PIPELINE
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

def create_logistic_model():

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
# 4. CHRONOLOGICAL OOF THRESHOLD FUNCTION
# ==========================================

def select_oof_threshold(target_name):

    y = train[target_name].reset_index(drop=True)

    years = np.sort(train["Year"].unique())

    splitter = TimeSeriesSplit(n_splits=4)

    oof_probabilities = np.full(len(train), np.nan)

    for fold, (train_year_idx, valid_year_idx) in enumerate(
        splitter.split(years), start=1
    ):

        fold_train_years = years[train_year_idx]
        fold_valid_years = years[valid_year_idx]

        train_positions = np.flatnonzero(
            train["Year"].isin(fold_train_years).to_numpy()
        )

        valid_positions = np.flatnonzero(
            train["Year"].isin(fold_valid_years).to_numpy()
        )

        fold_model = create_logistic_model()

        fold_model.fit(
            X_train.iloc[train_positions],
            y.iloc[train_positions]
        )

        probabilities = fold_model.predict_proba(
            X_train.iloc[valid_positions]
        )[:, 1]

        oof_probabilities[valid_positions] = probabilities

    valid_mask = ~np.isnan(oof_probabilities)

    actual = y.to_numpy()[valid_mask]
    scores = oof_probabilities[valid_mask]

    precision, recall, thresholds = precision_recall_curve(
        actual, scores
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        /
        (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_values)

    threshold = thresholds[best_index]

    print(f"\n{target_name} threshold:", round(threshold, 4))
    print("OOF observations:", len(actual))
    print("OOF positive cases:", int(actual.sum()))
    print("OOF F1:", round(f1_values[best_index], 4))

    return threshold

# ==========================================
# 5. FINAL CLASSIFICATION TESTING
# ==========================================

classification_results = []
classification_predictions = pd.DataFrame({
    "Country": test["Country"],
    "Year": test["Year"]
})

classification_targets = [
    ("Stagflation", "Stagflation"),
    ("Growth_Slowdown", "Growth slowdown")
]

for target_name, display_name in classification_targets:

    print(f"\n===== {display_name.upper()} TEST RESULTS =====")

    # Select threshold using training data only
    threshold = select_oof_threshold(target_name)

    y_train = train[target_name]
    y_test = test[target_name]

    # Train final classifier on all training observations
    model = create_logistic_model()
    model.fit(X_train, y_train)

    # Test predictions
    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, probabilities)

    pr_auc = average_precision_score(y_test, probabilities)

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    print("Test positive cases:", int(y_test.sum()))
    print("Threshold:", round(threshold, 4))
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nConfusion Matrix:")
    print(matrix)

    print("Predicted positive cases:", int(predictions.sum()))

    classification_results.append({
        "Task": display_name,
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc
    })

    classification_predictions[
        f"Actual_{target_name}"
    ] = y_test.to_numpy()

    classification_predictions[
        f"Predicted_{target_name}"
    ] = predictions

    classification_predictions[
        f"{target_name}_Probability"
    ] = probabilities

    # Save final trained classifier
    model_filename = (
        "logistic_regression_stagflation_final.pkl"
        if target_name == "Stagflation"
        else "logistic_regression_growth_slowdown_final.pkl"
    )

    joblib.dump(model, ROOT / "models" / model_filename)

# ==========================================
# 6. REGRESSION TESTING
# ==========================================

print("\n===== REGRESSION TEST RESULTS =====")

regression_results = []
regression_predictions = pd.DataFrame({
    "Country": test["Country"],
    "Year": test["Year"]
})

# Persistence forecasts for all three variables
regression_variables = [
    ("Inflation", "Inflation_next_year"),
    ("GDP_growth", "GDP_growth_next_year"),
    ("Unemployment", "Unemployment_next_year")
]

for variable, target in regression_variables:

    actual = test[target].to_numpy()

    persistence_predictions = test[variable].to_numpy()

    mae = mean_absolute_error(
        actual, persistence_predictions
    )

    rmse = np.sqrt(
        mean_squared_error(actual, persistence_predictions)
    )

    r2 = r2_score(actual, persistence_predictions)

    print(f"\n{variable} — Persistence")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R²:", round(r2, 4))

    regression_results.append({
        "Variable": variable,
        "Model": "Persistence",
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    regression_predictions[
        f"Actual_{variable}"
    ] = actual

    regression_predictions[
        f"Persistence_{variable}"
    ] = persistence_predictions

# Load selected GDP growth XGBoost model
xgb_path = ROOT / "models" / "gdp_growth_xgboost.pkl"

if not xgb_path.exists():
    raise FileNotFoundError(
        f"Could not find {xgb_path}. "
        "Check the saved GDP growth XGBoost model filename."
    )

gdp_xgb = joblib.load(xgb_path)

gdp_actual = test["GDP_growth_next_year"].to_numpy()

gdp_xgb_predictions = gdp_xgb.predict(X_test)

xgb_mae = mean_absolute_error(
    gdp_actual, gdp_xgb_predictions
)

xgb_rmse = np.sqrt(
    mean_squared_error(gdp_actual, gdp_xgb_predictions)
)

xgb_r2 = r2_score(
    gdp_actual, gdp_xgb_predictions
)

print("\nGDP Growth — XGBoost")
print("MAE:", round(xgb_mae, 4))
print("RMSE:", round(xgb_rmse, 4))
print("R²:", round(xgb_r2, 4))

regression_results.append({
    "Variable": "GDP_growth",
    "Model": "XGBoost",
    "MAE": xgb_mae,
    "RMSE": xgb_rmse,
    "R2": xgb_r2
})

regression_predictions[
    "XGBoost_GDP_growth"
] = gdp_xgb_predictions

# ==========================================
# 7. SAVE ALL RESULTS
# ==========================================

results_folder = ROOT / "data"
models_folder = ROOT / "models"

models_folder.mkdir(exist_ok=True)

classification_results_df = pd.DataFrame(
    classification_results
)

regression_results_df = pd.DataFrame(
    regression_results
)

classification_results_df.to_csv(
    results_folder / "final_classification_test_results.csv",
    index=False
)

regression_results_df.to_csv(
    results_folder / "final_regression_test_results.csv",
    index=False
)

classification_predictions.to_csv(
    results_folder / "final_classification_test_predictions.csv",
    index=False
)

regression_predictions.to_csv(
    results_folder / "final_regression_test_predictions.csv",
    index=False
)

print("\n===== FINAL TESTING COMPLETED =====")
print("Classification results saved.")
print("Regression results saved.")
print("Classification predictions saved.")
print("Regression predictions saved.")
print("\nTest observations evaluated:", len(test))
