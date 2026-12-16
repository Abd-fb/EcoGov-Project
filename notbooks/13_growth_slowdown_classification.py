
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.dummy import DummyClassifier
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
    confusion_matrix
)

# ==========================================
# 1. LOAD DATA
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

train = pd.read_csv(
    project_folder / "data" / "train_data.csv"
)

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

print("Training observations:", len(train))
print("Validation observations:", len(validation))

print("\n===== CLASS DISTRIBUTION =====")
print("Training:")
print(y_train.value_counts().sort_index())

print("\nValidation:")
print(y_validation.value_counts().sort_index())

# ==========================================
# 3. PREPROCESSING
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

# ==========================================
# 4. DEFINE MODELS
# ==========================================

models = {

    "Majority Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            )
        )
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
# 5. TRAIN AND EVALUATE
# ==========================================

results = []
prediction_outputs = {}

for name, model in models.items():

    print(f"\n===== {name.upper()} =====")

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            X_validation
        )[:, 1]

    else:

        probabilities = None

    accuracy = accuracy_score(
        y_validation, predictions
    )

    precision = precision_score(
        y_validation, predictions, zero_division=0
    )

    recall = recall_score(
        y_validation, predictions, zero_division=0
    )

    f1 = f1_score(
        y_validation, predictions, zero_division=0
    )

    if probabilities is not None:

        roc_auc = roc_auc_score(
            y_validation, probabilities
        )

        pr_auc = average_precision_score(
            y_validation, probabilities
        )

    else:

        roc_auc = np.nan
        pr_auc = np.nan

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print(
        "ROC-AUC:",
        round(roc_auc, 4) if not np.isnan(roc_auc) else "N/A"
    )
    print(
        "PR-AUC:",
        round(pr_auc, 4) if not np.isnan(pr_auc) else "N/A"
    )

    print("\nConfusion Matrix:")
    print(matrix)

    print("Predicted positive cases:", int(predictions.sum()))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc
    })

    prediction_outputs[name] = {
        "predictions": predictions,
        "probabilities": probabilities
    }

    # Save machine-learning models
    if name != "Majority Baseline":

        safe_name = name.lower().replace(" ", "_")

        model_path = (
            project_folder / "models" /
            f"{safe_name}_growth_slowdown.pkl"
        )

        joblib.dump(model, model_path)

# ==========================================
# 6. SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n===== FINAL CLASSIFICATION COMPARISON =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    project_folder / "data" /
    "growth_slowdown_classification_results.csv",
    index=False
)

# ==========================================
# 7. SAVE VALIDATION PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "Country": validation["Country"],
    "Year": validation["Year"],
    "Actual_Growth_Slowdown": y_validation
})

for name, output in prediction_outputs.items():

    safe_name = name.lower().replace(" ", "_")

    prediction_df[
        f"{safe_name}_prediction"
    ] = output["predictions"]

    if output["probabilities"] is not None:

        prediction_df[
            f"{safe_name}_probability"
        ] = output["probabilities"]

prediction_df.to_csv(
    project_folder / "data" /
    "growth_slowdown_validation_predictions.csv",
    index=False
)

print("\nResults saved successfully.")
print("\n===== GROWTH SLOWDOWN CLASSIFICATION COMPLETED =====")
