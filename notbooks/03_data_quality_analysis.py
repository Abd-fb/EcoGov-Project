
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. LOAD TRANSFORMED DATASET
# ==========================================

project_folder = Path(__file__).resolve().parents[1]

file_path = project_folder / "data" / "economic_data_long.csv"

df = pd.read_csv(file_path)

print("\n===== DATASET OVERVIEW =====")
print("Shape:", df.shape)
print("Countries:", df["Country"].nunique())
print("Year range:", df["Year"].min(), "-", df["Year"].max())

# ==========================================
# 2. DESCRIPTIVE STATISTICS
# ==========================================

variables = [
    "Inflation",
    "GDP_growth",
    "Unemployment"
]

print("\n===== DESCRIPTIVE STATISTICS =====")

print(
    df[variables]
    .describe()
    .round(3)
    .to_string()
)

print("\n===== MEDIAN =====")
print(df[variables].median().round(3))

print("\n===== SKEWNESS =====")
print(df[variables].skew().round(3))

# ==========================================
# 3. CHECK EXTREME VALUES
# ==========================================

print("\n===== LOWEST VALUES =====")

for variable in variables:

    print(f"\n{variable}")

    print(
        df.nsmallest(5, variable)[
            ["Country", "Year", variable]
        ].to_string(index=False)
    )

print("\n===== HIGHEST VALUES =====")

for variable in variables:

    print(f"\n{variable}")

    print(
        df.nlargest(5, variable)[
            ["Country", "Year", variable]
        ].to_string(index=False)
    )

# ==========================================
# 4. CHECK ECONOMICALLY SUSPICIOUS VALUES
# ==========================================

print("\n===== NEGATIVE VALUE CHECK =====")

print("Negative inflation:", (df["Inflation"] < 0).sum())
print("Negative GDP growth:", (df["GDP_growth"] < 0).sum())
print("Negative unemployment:", (df["Unemployment"] < 0).sum())

print("\n===== ZERO VALUE CHECK =====")

for variable in variables:
    print(variable, ":", (df[variable] == 0).sum())

# ==========================================
# 5. COUNTRY-LEVEL SUMMARY
# ==========================================

country_summary = (
    df.groupby("Country")[variables]
    .mean()
    .round(3)
)

print("\n===== COUNTRY-LEVEL AVERAGES =====")
print(country_summary.to_string())

# Save country summary
country_summary.to_csv(
    project_folder / "data" / "country_summary.csv"
)

# ==========================================
# 6. HISTOGRAMS
# ==========================================

for variable in variables:

    plt.figure(figsize=(9, 5))

    plt.hist(
        df[variable],
        bins=30,
        edgecolor="black"
    )

    plt.title(f"Distribution of {variable}")
    plt.xlabel(variable)
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        project_folder / "data" / f"{variable}_distribution.png"
    )

    plt.show()

# ==========================================
# 7. TIME TRENDS
# ==========================================

annual_summary = (
    df.groupby("Year")[variables]
    .mean()
)

print("\n===== ANNUAL GLOBAL SAMPLE AVERAGES =====")
print(annual_summary.round(3).to_string())

for variable in variables:

    plt.figure(figsize=(10, 5))

    plt.plot(
        annual_summary.index,
        annual_summary[variable],
        marker="o"
    )

    plt.title(f"Average {variable} Across 56 Countries")
    plt.xlabel("Year")
    plt.ylabel(variable)
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        project_folder / "data" / f"{variable}_trend.png"
    )

    plt.show()

# Save annual summary
annual_summary.to_csv(
    project_folder / "data" / "annual_summary.csv"
)

print("\n===== STAGE 4 ANALYSIS COMPLETED =====")
