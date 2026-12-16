
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

file_path = project_folder / "data" / "economic_data_long.csv"

df = pd.read_csv(file_path)

df = df.sort_values(
    ["Country", "Year"]
).reset_index(drop=True)

print("\n===== ORIGINAL DATASET =====")
print("Observations:", len(df))
print("Countries:", df["Country"].nunique())

# ==========================================
# 2. CREATE LAG FEATURES
# ==========================================

variables = [
    "Inflation",
    "GDP_growth",
    "Unemployment"
]

for variable in variables:

    df[f"{variable}_lag1"] = (
        df.groupby("Country")[variable].shift(1)
    )

    df[f"{variable}_lag2"] = (
        df.groupby("Country")[variable].shift(2)
    )

# ==========================================
# 3. HISTORICAL INFLATION AVERAGE
# ==========================================

df["Historical_inflation_avg"] = (
    df.groupby("Country")["Inflation"]
    .transform(
        lambda x: x.shift(1).expanding().mean()
    )
)

# ==========================================
# 4. POTENTIAL GROWTH PROXY
# ==========================================

df["Potential_growth"] = (
    df.groupby("Country")["GDP_growth"]
    .transform(
        lambda x: x.shift(1).rolling(
            window=5,
            min_periods=5
        ).mean()
    )
)

# ==========================================
# 5. NEW FEATURE: INFLATION VOLATILITY
# ==========================================

df["Inflation_volatility"] = (
    df.groupby("Country")["Inflation"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).std()
    )
)

# ==========================================
# 6. NEW FEATURE: INFLATION ACCELERATION
# ==========================================

df["Inflation_acceleration"] = (
    df["Inflation"] - df["Inflation_lag1"]
)

# ==========================================
# 7. NEW FEATURE: GDP GROWTH 3-YEAR AVERAGE
# ==========================================

df["GDP_growth_avg_3yr"] = (
    df.groupby("Country")["GDP_growth"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).mean()
    )
)

# ==========================================
# 8. NEW FEATURE: GDP GROWTH VOLATILITY
# ==========================================

df["GDP_growth_volatility"] = (
    df.groupby("Country")["GDP_growth"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).std()
    )
)

# ==========================================
# 9. NEW FEATURE: GDP GROWTH CHANGE
# ==========================================

df["GDP_growth_change"] = (
    df["GDP_growth"] - df["GDP_growth_lag1"]
)

# ==========================================
# 10. NEW FEATURE: UNEMPLOYMENT CHANGE
# ==========================================

df["Unemployment_change"] = (
    df["Unemployment"] - df["Unemployment_lag1"]
)

# ==========================================
# 11. NEW FEATURE: UNEMPLOYMENT 3-YEAR AVERAGE
# ==========================================

df["Unemployment_avg_3yr"] = (
    df.groupby("Country")["Unemployment"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).mean()
    )
)

# ==========================================
# 12. CREATE NEXT-YEAR TARGETS
# ==========================================

for variable in variables:

    df[f"{variable}_next_year"] = (
        df.groupby("Country")[variable].shift(-1)
    )

# ==========================================
# 13. STAGFLATION CLASSIFICATION
# ==========================================

high_inflation = (
    df["Inflation_next_year"] >
    df["Historical_inflation_avg"]
)

weak_growth = (
    (df["GDP_growth_next_year"] < 0) |
    (
        df["GDP_growth_next_year"] <
        df["Potential_growth"]
    )
)

rising_unemployment = (
    df["Unemployment_next_year"] >
    df["Unemployment"]
)

df["Stagflation"] = (
    high_inflation &
    weak_growth &
    rising_unemployment
).astype(int)

# ==========================================
# 14. GROWTH SLOWDOWN CLASSIFICATION
# ==========================================

df["Growth_Slowdown"] = (
    (
        df["GDP_growth_next_year"] -
        df["GDP_growth"]
    ) <= -2
).astype(int)

# ==========================================
# 15. REMOVE INCOMPLETE OBSERVATIONS
# ==========================================

required_columns = [

    "Inflation_lag1",
    "Inflation_lag2",

    "GDP_growth_lag1",
    "GDP_growth_lag2",

    "Unemployment_lag1",
    "Unemployment_lag2",

    "Historical_inflation_avg",
    "Potential_growth",

    "Inflation_volatility",
    "Inflation_acceleration",

    "GDP_growth_avg_3yr",
    "GDP_growth_volatility",
    "GDP_growth_change",

    "Unemployment_change",
    "Unemployment_avg_3yr",

    "Inflation_next_year",
    "GDP_growth_next_year",
    "Unemployment_next_year"
]

df = df.dropna(
    subset=required_columns
).reset_index(drop=True)

# ==========================================
# 16. DISPLAY RESULTS
# ==========================================

print("\n===== ADVANCED FEATURE ENGINEERING RESULTS =====")

print("Total observations:", len(df))
print("Total countries:", df["Country"].nunique())

print(
    "Year range:",
    df["Year"].min(),
    "-",
    df["Year"].max()
)

print("\n===== FINAL COLUMNS =====")

print(df.columns.tolist())

# ==========================================
# 17. CLASSIFICATION DISTRIBUTIONS
# ==========================================

print("\n===== STAGFLATION DISTRIBUTION =====")

print(
    df["Stagflation"]
    .value_counts()
    .sort_index()
)

print("\n===== GROWTH SLOWDOWN DISTRIBUTION =====")

print(
    df["Growth_Slowdown"]
    .value_counts()
    .sort_index()
)

print("\n===== CLASSIFICATION PERCENTAGES =====")

print(
    "Stagflation positive rate:",
    round(df["Stagflation"].mean() * 100, 2),
    "%"
)

print(
    "Growth slowdown positive rate:",
    round(df["Growth_Slowdown"].mean() * 100, 2),
    "%"
)

# ==========================================
# 18. CHECK MISSING VALUES
# ==========================================

print("\n===== MISSING VALUES =====")

print(df.isnull().sum())

# ==========================================
# 19. CHECK NEW FEATURES
# ==========================================

new_features = [

    "Inflation_volatility",
    "Inflation_acceleration",
    "GDP_growth_avg_3yr",
    "GDP_growth_volatility",
    "GDP_growth_change",
    "Unemployment_change",
    "Unemployment_avg_3yr"

]

print("\n===== NEW FEATURE SUMMARY =====")

print(
    df[new_features].describe().round(3)
)

# ==========================================
# 20. SAVE FEATURE-ENGINEERED DATASET
# ==========================================

output_path = (
    project_folder / "data" / "economic_data_features.csv"
)

df.to_csv(
    output_path,
    index=False
)

print("\nAdvanced feature-engineered dataset saved successfully!")

print(output_path)

print("\n===== STAGE 1 FEATURE ENGINEERING COMPLETED =====")
