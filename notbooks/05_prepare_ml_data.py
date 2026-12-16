
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD FEATURE-ENGINEERED DATA
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

file_path = (
    project_folder / "data" / "economic_data_features.csv"
)

df = pd.read_csv(file_path)

# Ensure chronological ordering within each country
df = df.sort_values(
    ["Country", "Year"]
).reset_index(drop=True)

print("\n===== DATASET LOADED =====")
print("Shape:", df.shape)
print("Countries:", df["Country"].nunique())
print("Year range:", df["Year"].min(), "-", df["Year"].max())


# ==========================================
# 2. DEFINE NUMERICAL INPUT FEATURES
# ==========================================

numeric_features = [

    # Original features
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
    "Potential_growth",

    # Advanced features
    "Inflation_volatility",
    "Inflation_acceleration",

    "GDP_growth_avg_3yr",
    "GDP_growth_volatility",
    "GDP_growth_change",

    "Unemployment_change",
    "Unemployment_avg_3yr"
]


# ==========================================
# 3. ONE-HOT ENCODE COUNTRY IDENTITY
# ==========================================

country_encoded = pd.get_dummies(
    df["Country"],
    prefix="Country",
    dtype=int
)

X = pd.concat(
    [
        df[numeric_features].reset_index(drop=True),
        country_encoded.reset_index(drop=True)
    ],
    axis=1
)

print("\n===== INPUT FEATURES CREATED =====")
print("Numerical features:", len(numeric_features))
print("Country features:", len(country_encoded.columns))
print("Total input features:", X.shape[1])


# ==========================================
# 4. DEFINE PREDICTION TARGETS
# ==========================================

regression_targets = [

    "Inflation_next_year",
    "GDP_growth_next_year",
    "Unemployment_next_year"

]

classification_targets = [

    "Stagflation",
    "Growth_Slowdown"

]

all_targets = (
    regression_targets +
    classification_targets
)


# ==========================================
# 5. CHECK REQUIRED COLUMNS
# ==========================================

required_columns = (
    ["Country", "Year"] +
    numeric_features +
    all_targets
)

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ==========================================
# 6. CHECK MISSING VALUES
# ==========================================

print("\n===== MISSING VALUE CHECK =====")

missing_features = X.isnull().sum().sum()

missing_targets = (
    df[all_targets].isnull().sum().sum()
)

print("Missing predictor values:", missing_features)
print("Missing target values:", missing_targets)

if missing_features > 0 or missing_targets > 0:

    raise ValueError(
        "Missing values detected in predictors or targets. "
        "Resolve them before creating the ML splits."
    )


# ==========================================
# 7. CHRONOLOGICAL DATA SPLIT
# ==========================================

train_mask = df["Year"] <= 2017

validation_mask = (
    (df["Year"] >= 2018) &
    (df["Year"] <= 2021)
)

test_mask = (
    (df["Year"] >= 2022) &
    (df["Year"] <= 2024)
)

splits = {

    "train": train_mask,
    "validation": validation_mask,
    "test": test_mask

}


# ==========================================
# 8. CHECK SPLIT INTEGRITY
# ==========================================

print("\n===== SPLIT INTEGRITY CHECK =====")

# Check for overlapping periods

assert not (
    train_mask & validation_mask
).any(), "Training and validation overlap!"

assert not (
    train_mask & test_mask
).any(), "Training and test overlap!"

assert not (
    validation_mask & test_mask
).any(), "Validation and test overlap!"


# Check that every observation is assigned

assert (
    train_mask |
    validation_mask |
    test_mask
).all(), "Some observations are outside the defined periods!"


# Check duplicate country-year observations

assert not df.duplicated(
    ["Country", "Year"]
).any(), "Duplicate country-year observations found!"


print("No overlapping periods.")
print("No unassigned observations.")
print("No duplicate country-year observations.")


# ==========================================
# 9. CREATE AND SAVE EACH SPLIT
# ==========================================

for split_name, mask in splits.items():

    X_split = X.loc[mask].copy()

    targets_split = df.loc[
        mask,
        all_targets
    ].copy()

    prepared_data = pd.concat(
        [

            df.loc[
                mask,
                ["Country", "Year"]
            ].reset_index(drop=True),

            X_split.reset_index(drop=True),

            targets_split.reset_index(drop=True)

        ],
        axis=1
    )

    output_path = (
        project_folder /
        "data" /
        f"{split_name}_data.csv"
    )

    prepared_data.to_csv(
        output_path,
        index=False
    )

    print(
        f"\n===== {split_name.upper()} DATA ====="
    )

    print("Observations:", len(prepared_data))

    print(
        "Countries:",
        prepared_data["Country"].nunique()
    )

    print(
        "Years:",
        prepared_data["Year"].min(),
        "-",
        prepared_data["Year"].max()
    )

    print(
        "Input features:",
        X.shape[1]
    )

    print("\nClassification distribution:")

    for target in classification_targets:

        print(f"\n{target}")

        print(
            prepared_data[target]
            .value_counts()
            .sort_index()
            .to_dict()
        )

    print("\nSaved:", output_path)


# ==========================================
# 10. FINAL FEATURE VALIDATION
# ==========================================

print("\n===== FINAL FEATURE VALIDATION =====")

print("Numerical features:", len(numeric_features))

print("Country features:", len(country_encoded.columns))

print("Total model input features:", X.shape[1])

print("\nNumerical feature columns:")

print(numeric_features)


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n===== FINAL SPLIT SUMMARY =====")

for split_name, mask in splits.items():

    print(
        f"{split_name.upper()}: "
        f"{mask.sum()} observations"
    )

print("\n===== STAGE 2 COMPLETED SUCCESSFULLY =====")
