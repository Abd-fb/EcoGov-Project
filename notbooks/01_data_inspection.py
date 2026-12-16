
import pandas as pd
from pathlib import Path

# Locate project folder
project_folder = Path(__file__).resolve().parents[1]

# Load dataset
file_path = project_folder / "data" / "economic_data.xlsx"
df = pd.read_excel(file_path)

# ==========================================
# 1. DATASET OVERVIEW
# ==========================================

print("\n===== DATASET OVERVIEW =====")
print("Dataset shape:", df.shape)
print("Total rows:", len(df))
print("Total columns:", len(df.columns))

# ==========================================
# 2. COLUMN INFORMATION
# ==========================================

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== DATA TYPES =====")
print(df.dtypes)

# ==========================================
# 3. SAMPLE DATA
# ==========================================

print("\n===== FIRST 10 ROWS =====")
print(df.head(10).to_string())

# ==========================================
# 4. MISSING VALUES
# ==========================================

print("\n===== MISSING VALUES =====")
print(df.isnull().sum().to_string())

print("\nTotal missing values:", df.isnull().sum().sum())

# ==========================================
# 5. DUPLICATE RECORDS
# ==========================================

print("\n===== DUPLICATE RECORDS =====")
print("Total duplicates:", df.duplicated().sum())

# ==========================================
# 6. COUNTRY AND YEAR INFORMATION
# ==========================================

if "Country" in df.columns:
    print("\n===== COUNTRY INFORMATION =====")
    print("Unique countries:", df["Country"].nunique())
    print(df["Country"].drop_duplicates().tolist())

if "Year" in df.columns:
    print("\n===== YEAR INFORMATION =====")
    print("Earliest year:", df["Year"].min())
    print("Latest year:", df["Year"].max())

    print("\nObservations by year:")
    print(df["Year"].value_counts().sort_index().to_string())

# ==========================================
# 7. NUMERICAL SUMMARY
# ==========================================

print("\n===== NUMERICAL SUMMARY =====")
print(df.describe().to_string())

print("\n===== INSPECTION COMPLETED =====")
