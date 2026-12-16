
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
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

# ==========================================
# 1. LOAD DATA
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

train = pd.read_csv(project_folder / "data" / "train_data.csv")
validation = pd.read_csv(project_folder / "data" / "validation_data.csv")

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

y_train = train["Stagflation"]
y_validation = validation["Stagflation"]

# ==========================================
# 3. CALCULATE CLASS WEIGHT
# ==========================================

negative_cases = int((y_train == 0).sum())
positive_cases = int((y_train == 1).sum())

class_weight = negative_cases / positive_cases

print("Negative training cases:", negative_cases)
print("Positive training cases:", positive_cases)
print("Positive class weight:", round(class_weight, 4))

# ==========================================
# 4. TRAIN XGBOOST CLASSIFIER
# ==========================================

model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=3,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=class_weight,
    objective="binary:logistic",
    eval_metric="logloss",
    reg_lambda=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ==========================================
# 5. MAKE VALIDATION PREDICTIONS
# ==========================================

probabilities = model.predict_proba(X_validation)[:, 1]

# Initial classification threshold
threshold = 0.50

predictions = (
    probabilities >= threshold
).astype(int)

# ==========================================
# 6. CALCULATE PERFORMANCE METRICS
# ==========================================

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

print("\n===== XGBOOST STAGFLATION RESULTS =====")

print("Threshold:", threshold)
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

print("\nPredicted positive cases:", int(predictions.sum()))

# ==========================================
# 7. SAVE MODEL
# ==========================================

models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

model_path = models_folder / "xgboost_stagflation.pkl"

joblib.dump(model, model_path)

# ==========================================
# 8. SAVE VALIDATION PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "Country": validation["Country"],
    "Year": validation["Year"],
    "Actual_Stagflation": y_validation,
    "Predicted_Stagflation": predictions,
    "Stagflation_Probability": probabilities
})

prediction_path = (
    project_folder / "data" /
    "xgboost_stagflation_predictions.csv"
)

prediction_df.to_csv(prediction_path, index=False)

print("\nModel saved:", model_path)
print("Predictions saved:", prediction_path)

print("\n===== XGBOOST STAGFLATION COMPLETED =====")
