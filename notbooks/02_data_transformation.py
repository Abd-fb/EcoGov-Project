
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD ORIGINAL DATASET
# ==========================================

project_folder = Path(__file__).resolve().parents[1]
file_path = project_folder / "data" / "economic_data.xlsx"

df = pd.read_excel(file_path)

print("\n===== ORIGINAL DATASET =====")
print("Shape:", df.shape)

# ==========================================
# 2. EXTRACT YEARS
# ==========================================

years = pd.to_numeric(df["Year"], errors="coerce")

# ==========================================
# 3. TRANSFORM WIDE DATA INTO LONG FORMAT
# ==========================================

all_data = []

columns = df.columns.tolist()

# First column is Year.
# Each country has three consecutive indicator columns.

for i in range(1, len(columns), 3):

    # Extract clean country name
    country = columns[i].split(" - ")[0]

    country_data = pd.DataFrame({

        "Country": country,

        "Year": years,

        "Inflation": pd.to_numeric(
            df.iloc[:, i],
            errors="coerce"
        ),

        "GDP_growth": pd.to_numeric(
            df.iloc[:, i + 1],
            errors="coerce"
        ),

        "Unemployment": pd.to_numeric(
            df.iloc[:, i + 2],
            errors="coerce"
        )

    })

    all_data.append(country_data)

# Combine all countries
long_df = pd.concat(all_data, ignore_index=True)

# ==========================================
# 4. CLEAN AND SORT DATA
# ==========================================

long_df = long_df.dropna(subset=["Year"])

long_df["Year"] = long_df["Year"].astype(int)

long_df = long_df.sort_values(
    by=["Country", "Year"]
).reset_index(drop=True)

# ==========================================
# 5. DATASET VALIDATION
# ==========================================

print("\n===== TRANSFORMED DATASET =====")

print("Total observations:", len(long_df))
print("Total countries:", long_df["Country"].nunique())

print(
    "Year range:",
    long_df["Year"].min(),
    "-",
    long_df["Year"].max()
)

print("\n===== FIRST 10 OBSERVATIONS =====")
print(long_df.head(10).to_string(index=False))

print("\n===== LAST 10 OBSERVATIONS =====")
print(long_df.tail(10).to_string(index=False))

print("\n===== MISSING VALUES =====")
print(long_df.isnull().sum())

print("\n===== DUPLICATE COUNTRY-YEAR RECORDS =====")
print(
    long_df.duplicated(
        subset=["Country", "Year"]
    ).sum()
)

print("\n===== OBSERVATIONS BY COUNTRY =====")
print(long_df.groupby("Country").size().to_string())

# ==========================================
# 6. SAVE TRANSFORMED DATASET
# ==========================================

output_path = (
    project_folder / "data" / "economic_data_long.csv"
)

long_df.to_csv(output_path, index=False)

print("\nLong-format dataset saved successfully!")
print(output_path)
