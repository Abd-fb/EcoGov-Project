
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "economic_data_long.csv"
OUTPUT_PATH = ROOT / "data"

TARGETS = [
    "Inflation",
    "GDP_growth",
    "Unemployment"
]

# Candidate ARIMA orders
ARIMA_ORDERS = [
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 1),
    (1, 1, 1),
    (2, 1, 0),
    (2, 1, 1),
    (1, 0, 1),
    (2, 0, 1)
]

TRAIN_END = 2017
VALIDATION_YEARS = range(2018, 2022)
TEST_YEARS = range(2022, 2025)

# ============================================================
# 2. LOAD AND CHECK DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

df = df.sort_values(
    ["Country", "Year"]
).reset_index(drop=True)

print("=" * 65)
print("ARIMA FORECASTING EXPERIMENT")
print("=" * 65)

print("Dataset shape:", df.shape)
print("Countries:", df["Country"].nunique())
print("Year range:", df["Year"].min(), "-", df["Year"].max())

# ============================================================
# 3. SELECT ARIMA ORDER USING TRAINING DATA ONLY
# ============================================================

def select_arima_order(training_series):

    best_order = None
    best_aic = np.inf

    for order in ARIMA_ORDERS:

        try:

            model = ARIMA(
                training_series,
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )

            fitted = model.fit()

            if np.isfinite(fitted.aic) and fitted.aic < best_aic:

                best_aic = fitted.aic
                best_order = order

        except Exception:
            continue

    return best_order


# ============================================================
# 4. ROLLING ONE-YEAR-AHEAD FORECASTING
# ============================================================

results = []

countries = sorted(df["Country"].unique())

total_tasks = len(countries) * len(TARGETS)
completed_tasks = 0

for country in countries:

    country_data = df[
        df["Country"] == country
    ].sort_values("Year").copy()

    country_data = country_data.set_index("Year")

    for target in TARGETS:

        completed_tasks += 1

        series = country_data[target].dropna()

        # Training observations only
        initial_training = series[
            series.index <= TRAIN_END
        ]

        if len(initial_training) < 12:
            print(
                f"Skipping {country} - {target}: "
                "insufficient training observations."
            )
            continue

        # Select order using 1999-2017 only
        selected_order = select_arima_order(
            initial_training
        )

        if selected_order is None:

            print(
                f"Skipping {country} - {target}: "
                "no ARIMA model could be fitted."
            )

            continue

        # Rolling one-step-ahead evaluation
        for year in list(VALIDATION_YEARS) + list(TEST_YEARS):

            actual = series.get(year)

            previous = series[
                series.index < year
            ]

            if pd.isna(actual) or len(previous) < 12:
                continue

            try:

                fitted_model = ARIMA(
                    previous,
                    order=selected_order,
                    enforce_stationarity=True,
                    enforce_invertibility=True
                ).fit()

                arima_forecast = float(
                    fitted_model.forecast(steps=1).iloc[0]
                )

                persistence_forecast = float(
                    previous.iloc[-1]
                )

                results.append({

                    "Country": country,
                    "Variable": target,
                    "Year": int(year),
                    "Actual": float(actual),

                    "ARIMA_Order": str(selected_order),

                    "ARIMA_Forecast": arima_forecast,

                    "Persistence_Forecast": persistence_forecast

                })

            except Exception as error:

                print(
                    f"Forecast failed: {country}, "
                    f"{target}, {year}: {error}"
                )

    if completed_tasks % 15 == 0:

        print(
            f"Progress: {completed_tasks}/{total_tasks} "
            f"country-variable combinations completed."
        )


# ============================================================
# 5. SAVE FORECAST PREDICTIONS
# ============================================================

predictions = pd.DataFrame(results)

if predictions.empty:
    raise ValueError("No ARIMA forecasts were successfully generated.")

predictions["Period"] = np.where(
    predictions["Year"] <= 2021,
    "Validation",
    "Test"
)

predictions.to_csv(
    OUTPUT_PATH / "arima_forecasting_predictions.csv",
    index=False
)

print("\nForecast predictions saved.")


# ============================================================
# 6. CALCULATE PERFORMANCE METRICS
# ============================================================

def calculate_metrics(group, forecast_column):

    actual = group["Actual"]
    predicted = group[forecast_column]

    return {

        "MAE": mean_absolute_error(
            actual,
            predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "R2": r2_score(
            actual,
            predicted
        ),

        "Observations": len(group)

    }


metric_results = []

for (variable, period), group in predictions.groupby(
    ["Variable", "Period"]
):

    for model_name, forecast_column in [

        ("ARIMA", "ARIMA_Forecast"),

        ("Persistence", "Persistence_Forecast")

    ]:

        metrics = calculate_metrics(
            group,
            forecast_column
        )

        metric_results.append({

            "Variable": variable,
            "Period": period,
            "Model": model_name,
            **metrics

        })


metrics_df = pd.DataFrame(metric_results)

metrics_df.to_csv(
    OUTPUT_PATH / "arima_forecasting_metrics.csv",
    index=False
)


# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("ARIMA VS PERSISTENCE: PERFORMANCE RESULTS")
print("=" * 65)

print(
    metrics_df.round(4).to_string(index=False)
)

print("\n" + "=" * 65)
print("ARIMA ORDER DISTRIBUTION")
print("=" * 65)

order_distribution = (
    predictions[
        ["Country", "Variable", "ARIMA_Order"]
    ]
    .drop_duplicates()
    .groupby(["Variable", "ARIMA_Order"])
    .size()
    .reset_index(name="Countries")
)

print(
    order_distribution.to_string(index=False)
)

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)

print(
    "\nFiles created:"
    "\n1. arima_forecasting_predictions.csv"
    "\n2. arima_forecasting_metrics.csv"
)
