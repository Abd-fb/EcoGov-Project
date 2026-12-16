
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# ==========================================
# 1. LOAD TRAINING AND VALIDATION DATA
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

train = pd.read_csv(
    project_folder / "data" / "train_data.csv"
)

validation = pd.read_csv(
    project_folder / "data" / "validation_data.csv"
)

print("Training observations:", len(train))
print("Validation observations:", len(validation))

# ==========================================
# 2. DEFINE INPUT FEATURES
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

y_train = train["Stagflation"]
y_validation = validation["Stagflation"]

print("\n===== CLASS DISTRIBUTION =====")

print("Training:")
print(y_train.value_counts().sort_index().to_dict())

print("Validation:")
print(y_validation.value_counts().sort_index().to_dict())

print(
    "Training positive rate:",
    round(y_train.mean() * 100, 2), "%"
)

print(
    "Validation positive rate:",
    round(y_validation.mean() * 100, 2), "%"
)

# ==========================================
# 3. PREPROCESSING FOR LOGISTIC REGRESSION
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
        (
            "country",
            "passthrough",
            country_features
        )
    ]
)

# ==========================================
# 4. DEFINE CLASSIFICATION MODELS
# ==========================================

models = {

    "Majority Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

# ==========================================
# 5. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
prediction_results = []

models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

for model_name, model in models.items():

    print(f"\n===== {model_name.upper()} =====")

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_validation)[:, 1]
    else:
        probabilities = np.zeros(len(X_validation))

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    precision = precision_score(
        y_validation,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        predictions,
        zero_division=0
    )

    if model_name != "Majority Baseline":
        roc_auc = roc_auc_score(
            y_validation,
            probabilities
        )

        pr_auc = average_precision_score(
            y_validation,
            probabilities
        )
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4) if not np.isnan(roc_auc) else "N/A")
    print("PR-AUC:", round(pr_auc, 4) if not np.isnan(pr_auc) else "N/A")

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        )
    )

    print(
        "Predicted positive cases:",
        int(predictions.sum())
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc
    })

    prediction_results.append(
        pd.DataFrame({
            "Country": validation["Country"],
            "Year": validation["Year"],
            "Actual_Stagflation": y_validation,
            "Predicted_Stagflation": predictions,
            "Stagflation_Probability": probabilities,
            "Model": model_name
        })
    )

    if model_name != "Majority Baseline":
        model_filename = (
            model_name.lower().replace(" ", "_")
            + "_stagflation.pkl"
        )

        joblib.dump(
            model,
            models_folder / model_filename
        )

# ==========================================
# 6. SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_path = (
    project_folder / "data" /
    "stagflation_classification_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

predictions_df = pd.concat(
    prediction_results,
    ignore_index=True
)

predictions_path = (
    project_folder / "data" /
    "stagflation_validation_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

print("\n===== FINAL CLASSIFICATION COMPARISON =====")
print(results_df.round(4).to_string(index=False))

print("\nResults saved:", results_path)
print("Predictions saved:", predictions_path)

print("\n===== STAGFLATION CLASSIFICATION COMPLETED =====")
