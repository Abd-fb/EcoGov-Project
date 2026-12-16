
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import pycountry

from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EcoGov | Economic Policy Simulator",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

# EcoGov global palette
GREEN = "#75AD83"
LIGHT_GREEN = "#E5F3E8"

BLUE = "#6CA6D9"
LIGHT_BLUE = "#E5F0FA"

ORANGE = "#E9A15B"
LIGHT_ORANGE = "#FFF0DF"

YELLOW = "#E5C85B"
LIGHT_YELLOW = "#FFF8D9"

RED = "#D97979"
LIGHT_RED = "#FBE8E7"

BLACK = "#20252B"
DARK = "#303B46"
MUTED = "#73808D"
WHITE = "#FFFFFF"
BACKGROUND = "#F7F9FA"
BORDER = "#E2E8ED"

# Final classification thresholds
STAGFLATION_THRESHOLD = 0.47
SLOWDOWN_THRESHOLD = 0.30


# ============================================================
# 2. COUNTRY FLAG AND COUNTRY THEME DEFINITIONS
# ============================================================

COUNTRY_ALIASES = {
    "Egypt, Arab Rep.": "EG",
    "Iran, Islamic Rep.": "IR",
    "Kyrgyz Republic": "KG",
    "Lao PDR": "LA",
    "Russian Federation": "RU",
    "Slovak Republic": "SK",
    "Syrian Arab Republic": "SY",
    "Turkiye": "TR",
    "Turkey": "TR",
    "Venezuela, RB": "VE",
    "West Bank and Gaza": "PS",
    "Yemen, Rep.": "YE",
    "Congo, Dem. Rep.": "CD",
    "Congo, Rep.": "CG",
    "Korea, Rep.": "KR",
    "Korea, Dem. People's Rep.": "KP",
    "Micronesia, Fed. Sts.": "FM",
    "Gambia, The": "GM",
    "Bahamas, The": "BS",
    "Cote d'Ivoire": "CI",
    "Côte d'Ivoire": "CI",
    "Hong Kong SAR, China": "HK",
    "Macao SAR, China": "MO",
    "Brunei Darussalam": "BN",
    "Timor-Leste": "TL",
    "Czechia": "CZ",
}

# Country-specific accent colours.
# The global EcoGov background palette remains consistent.
COUNTRY_THEMES = {
    "AL": ("#D62828", "#202020"),
    "PK": ("#087A45", "#FFFFFF"),
    "BD": ("#087A45", "#D62828"),
    "IN": ("#E88A32", "#16834B"),
    "TR": ("#D62828", "#FFFFFF"),
    "CN": ("#D62828", "#E5C85B"),
    "JP": ("#D62828", "#FFFFFF"),
    "KR": ("#D62828", "#202020"),
    "UA": ("#3986D5", "#E5C85B"),
    "RU": ("#3976B8", "#D94C4C"),
    "BR": ("#16834B", "#E5C85B"),
    "ZA": ("#16834B", "#D94C4C"),
    "NG": ("#16834B", "#FFFFFF"),
    "EG": ("#D62828", "#202020"),
    "ID": ("#D62828", "#FFFFFF"),
    "MY": ("#3976B8", "#D62828"),
    "TH": ("#C94D55", "#3976B8"),
    "VN": ("#D62828", "#E5C85B"),
    "PH": ("#3976B8", "#D62828"),
    "KE": ("#202020", "#16834B"),
    "GH": ("#D62828", "#16834B"),
    "ET": ("#16834B", "#E5C85B"),
    "SA": ("#087A45", "#FFFFFF"),
    "IR": ("#16834B", "#D62828"),
    "MX": ("#16834B", "#D62828"),
    "AR": ("#3986D5", "#E5C85B"),
    "CO": ("#E5C85B", "#3976B8"),
    "PE": ("#D62828", "#FFFFFF"),
    "CL": ("#3976B8", "#D62828"),
    "LK": ("#D69B35", "#16834B"),
    "NP": ("#D62828", "#3976B8"),
    "MM": ("#E5C85B", "#16834B"),
    "KH": ("#3976B8", "#D62828"),
    "LA": ("#D62828", "#3976B8"),
    "UZ": ("#3986D5", "#16834B"),
    "KZ": ("#3986D5", "#E5C85B"),
    "AZ": ("#3986D5", "#16834B"),
    "GE": ("#D62828", "#FFFFFF"),
    "AM": ("#D97945", "#3976B8"),
    "JO": ("#16834B", "#D62828"),
    "MA": ("#D62828", "#E5C85B"),
    "TN": ("#D62828", "#FFFFFF"),
    "DZ": ("#16834B", "#D62828"),
    "SN": ("#16834B", "#E5C85B"),
    "CI": ("#E88A32", "#16834B"),
    "CM": ("#16834B", "#D62828"),
    "UG": ("#202020", "#E5C85B"),
    "TZ": ("#16834B", "#3986D5"),
    "ZM": ("#16834B", "#D97945"),
    "ZW": ("#16834B", "#E5C85B"),
    "RW": ("#3986D5", "#E5C85B"),
    "CD": ("#3986D5", "#D97945"),
    "CG": ("#16834B", "#D97945"),
    "BO": ("#D62828", "#E5C85B"),
    "EC": ("#E5C85B", "#3976B8"),
    "PY": ("#D62828", "#3976B8"),
    "VE": ("#E5C85B", "#3976B8"),
    "DO": ("#D62828", "#3976B8"),
    "HN": ("#3986D5", "#FFFFFF"),
    "GT": ("#3986D5", "#FFFFFF"),
    "SV": ("#3986D5", "#FFFFFF"),
    "NI": ("#3986D5", "#FFFFFF"),
    "CR": ("#3976B8", "#D62828"),
    "PA": ("#D62828", "#3976B8"),
}

DEFAULT_THEME = {
    "primary": GREEN,
    "secondary": BLUE,
    "light": LIGHT_GREEN,
}


def get_country_code(country):

    if country in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[country]

    try:
        result = pycountry.countries.search_fuzzy(country)
        return result[0].alpha_2

    except LookupError:
        return None


def get_country_theme(country_code):

    if country_code and country_code in COUNTRY_THEMES:

        primary, secondary = COUNTRY_THEMES[country_code]

        return {
            "primary": primary,
            "secondary": secondary,
            "light": LIGHT_BLUE
        }

    return DEFAULT_THEME


# ============================================================
# 3. LOAD DATA AND MODELS
# ============================================================

@st.cache_data
def load_data():

    features = pd.read_csv(
        DATA / "economic_data_features.csv"
    )

    training = pd.read_csv(
        DATA / "train_data.csv"
    )

    return features, training


@st.cache_resource
def load_models():

    return {
        "gdp": joblib.load(
            MODELS / "gdp_growth_xgboost.pkl"
        ),

        "stagflation": joblib.load(
            MODELS / "final_stagflation_logistic.pkl"
        ),

        "slowdown": joblib.load(
            MODELS / "final_growth_slowdown_logistic.pkl"
        )
    }


try:

    features, training = load_data()
    models = load_models()

except Exception as error:

    st.error(
        f"Could not load project data or models: {error}"
    )

    st.stop()


# ============================================================
# 4. FEATURE DEFINITIONS
# ============================================================

original_features = [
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

expanded_features = original_features + [
    "Inflation_volatility",
    "Inflation_acceleration",
    "GDP_growth_avg_3yr",
    "GDP_growth_volatility",
    "GDP_growth_change",
    "Unemployment_change",
    "Unemployment_avg_3yr"
]

country_features = [
    column for column in training.columns
    if column.startswith("Country_")
]


# ============================================================
# 5. COUNTRY SELECTION
# ============================================================

st.sidebar.markdown(
    """
    <div style="padding: 10px 0 5px 0;">
        <div style="font-size: 25px; font-weight: 800;
                    color: #20252B;">
            🌍 EcoGov
        </div>
        <div style="font-size: 12px; color: #73808D;">
            Economic Policy Simulator
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.markdown("### 🌐 Country Selection")

st.sidebar.caption(
    "Select a country to explore its economic outlook."
)

countries = sorted(features["Country"].unique())

selected_country = st.sidebar.selectbox(
    "Choose a developing country",
    countries
)

country_code = get_country_code(selected_country)
country_theme = get_country_theme(country_code)

if country_code:

    flag_url = (
        f"https://flagcdn.com/w160/{country_code.lower()}.png"
    )

    st.sidebar.image(
        flag_url,
        width=115
    )

else:

    st.sidebar.info(
        "Country flag could not be matched automatically."
    )

st.sidebar.markdown("---")

st.sidebar.markdown("### About EcoGov")

st.sidebar.caption(
    "An academic economic forecasting and hypothetical policy "
    "simulation platform covering 56 developing countries."
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Interface Theme")

st.sidebar.caption(
    "EcoGov uses a consistent pastel palette with country-inspired "
    "accent colours."
)


# ============================================================
# 6. DYNAMIC GLOBAL AND COUNTRY STYLING
# ============================================================

PRIMARY = country_theme["primary"]
SECONDARY = country_theme["secondary"]

st.markdown(
    f"""
    <style>

    :root {{
        --eco-green: #75AD83;
        --eco-light-green: #E5F3E8;
        --eco-blue: #6CA6D9;
        --eco-light-blue: #E5F0FA;
        --eco-orange: #E9A15B;
        --eco-light-orange: #FFF0DF;
        --eco-yellow: #E5C85B;
        --eco-light-yellow: #FFF8D9;
        --eco-red: #D97979;
        --eco-light-red: #FBE8E7;
        --eco-black: #20252B;
        --eco-muted: #73808D;
        --eco-primary: {PRIMARY};
        --eco-secondary: {SECONDARY};
    }}

    .stApp {{
        background: #F7F9FA;
        color: #20252B;
    }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(
            180deg,
            #E5F3E8 0%,
            #E5F0FA 100%
        );
        border-right: 1px solid #DCE6E7;
    }}

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {{
        color: #20252B;
    }}

    h1, h2, h3, h4 {{
        color: #20252B;
        letter-spacing: -0.4px;
    }}

    p, label {{
        color: #465563;
    }}

    [data-testid="stMetric"] {{
        background: #FFFFFF;
        border: 1px solid #E2E8ED;
        padding: 17px;
        border-radius: 15px;
        box-shadow: 0 3px 12px rgba(32, 37, 43, 0.035);
    }}

    [data-testid="stMetricLabel"] {{
        color: #73808D;
        font-weight: 600;
    }}

    [data-testid="stMetricValue"] {{
        color: #20252B;
        font-weight: 750;
    }}

    [data-testid="stMetricDelta"] {{
        font-size: 13px;
    }}

    [data-testid="stSidebar"] [data-testid="stMetric"] {{
        background: rgba(255,255,255,0.75);
    }}

    .main-header {{
        background: linear-gradient(
            115deg,
            #E5F3E8 0%,
            #E5F0FA 55%,
            #FFF0DF 100%
        );
        padding: 29px 32px;
        border-radius: 20px;
        border: 1px solid #DCE8E7;
        margin-bottom: 22px;
    }}

    .main-header h1 {{
        color: #20252B;
        font-size: 37px;
        font-weight: 850;
        margin-bottom: 7px;
    }}

    .main-header p {{
        color: #526575;
        font-size: 15px;
        margin-bottom: 3px;
    }}

    .section-heading {{
        font-size: 23px;
        font-weight: 800;
        color: #20252B;
        margin-bottom: 4px;
    }}

    .section-description {{
        color: #73808D;
        font-size: 13px;
        margin-bottom: 17px;
    }}

    .country-banner {{
        background: linear-gradient(
            115deg,
            {PRIMARY}20 0%,
            #E5F0FA 65%,
            #FFFFFF 100%
        );
        border: 1px solid {PRIMARY}55;
        border-left: 6px solid {PRIMARY};
        border-radius: 17px;
        padding: 22px 25px;
        margin: 10px 0 18px 0;
    }}

    .country-title {{
        font-size: 28px;
        font-weight: 850;
        color: #20252B;
        margin: 0;
    }}

    .country-subtitle {{
        font-size: 13px;
        color: #657482;
        margin-top: 6px;
    }}

    .country-tag {{
        display: inline-block;
        background: rgba(255,255,255,0.82);
        border: 1px solid #DDE5E9;
        color: #465563;
        border-radius: 20px;
        padding: 6px 12px;
        margin: 8px 6px 0 0;
        font-size: 12px;
        font-weight: 650;
    }}

    .forecast-card {{
        background: #FFFFFF;
        border: 1px solid #E2E8ED;
        border-radius: 16px;
        padding: 19px 19px 17px 19px;
        min-height: 165px;
        box-shadow: 0 3px 12px rgba(32,37,43,0.035);
    }}

    .forecast-top {{
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 13px;
    }}

    .forecast-icon {{
        width: 43px;
        height: 43px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 23px;
    }}

    .forecast-label {{
        color: #73808D;
        font-size: 13px;
        font-weight: 650;
    }}

    .forecast-value {{
        color: #20252B;
        font-size: 30px;
        font-weight: 850;
        letter-spacing: -1px;
        margin: 5px 0;
    }}

    .forecast-note {{
        color: #81909C;
        font-size: 11px;
        line-height: 1.5;
    }}

    .forecast-accent {{
        height: 4px;
        border-radius: 5px;
        margin-top: 14px;
    }}

    .risk-card {{
        background: #FFFFFF;
        border: 1px solid #E2E8ED;
        border-radius: 17px;
        padding: 18px;
        box-shadow: 0 3px 12px rgba(32,37,43,0.035);
    }}

    .risk-title {{
        font-size: 20px;
        font-weight: 800;
        color: #20252B;
        margin-bottom: 10px;
    }}

    .small-note {{
        color: #73808D;
        font-size: 12px;
    }}

    .info-panel {{
        background: #FFFFFF;
        border: 1px solid #E2E8ED;
        border-radius: 15px;
        padding: 18px;
    }}

    div.stButton > button {{
        border-radius: 10px;
        border: 1px solid #D8E1E7;
        font-weight: 650;
    }}

    div.stButton > button:hover {{
        border-color: {PRIMARY};
        color: {PRIMARY};
    }}

    div[data-testid="stSlider"] [role="slider"] {{
        background-color: {PRIMARY};
    }}

    [data-testid="stProgressBar"] > div > div {{
        background-color: {PRIMARY};
    }}

    div[data-testid="stExpander"] {{
        border: 1px solid #E2E8ED;
        border-radius: 13px;
        background: #FFFFFF;
    }}

    #MainMenu, footer {{
        visibility: hidden;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 7. MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="main-header">
        <h1>🌍 EcoGov</h1>
        <p><b>Economic Forecasting & Policy Simulation Platform</b></p>
        <p>
            Explore economic indicators, identify potential risks,
            and experiment with hypothetical policy allocations.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.info(
    "Important: Policy effects in this simulator are illustrative "
    "assumptions, not empirically estimated causal effects."
)


# ============================================================
# 8. MODEL INPUT PREPARATION
# ============================================================

def get_model_features(model, fallback_features, model_name):

    model_features = getattr(
        model,
        "feature_names_in_",
        None
    )

    if model_features is None and hasattr(model, "get_booster"):

        try:
            model_features = model.get_booster().feature_names

        except Exception:
            model_features = None

    if model_features is None:
        model_features = fallback_features

    model_features = list(model_features)

    if not model_features:
        raise ValueError(
            f"Could not identify expected features for {model_name}."
        )

    return model_features


def create_model_inputs(country):

    country_data = features[
        features["Country"] == country
    ].sort_values("Year")

    if country_data.empty:
        raise ValueError(
            "No feature data found for this country."
        )

    current_row = country_data.iloc[-1]

    country_template = training[
        training["Country"] == country
    ]

    if country_template.empty:
        raise ValueError(
            "Country not found in training data."
        )

    template = country_template.iloc[0]

    candidate_values = {}

    for column in expanded_features:

        if column not in current_row.index:
            raise ValueError(
                f"Missing feature in dataset: {column}"
            )

        candidate_values[column] = current_row[column]

    for column in country_features:

        if column not in template.index:
            raise ValueError(
                f"Missing country dummy: {column}"
            )

        candidate_values[column] = template[column]

    candidate = pd.DataFrame([candidate_values])

    original_model_features = (
        original_features + country_features
    )

    expanded_model_features = (
        expanded_features + country_features
    )

    gdp_model_features = get_model_features(
        models["gdp"],
        original_model_features,
        "GDP forecasting model"
    )

    stagflation_model_features = get_model_features(
        models["stagflation"],
        expanded_model_features,
        "Stagflation classifier"
    )

    slowdown_model_features = get_model_features(
        models["slowdown"],
        original_model_features,
        "Growth slowdown classifier"
    )

    required_feature_groups = {
        "GDP model": gdp_model_features,
        "Stagflation model": stagflation_model_features,
        "Growth slowdown model": slowdown_model_features
    }

    for model_name, model_features in required_feature_groups.items():

        missing = [
            column for column in model_features
            if column not in candidate.columns
        ]

        if missing:
            raise ValueError(
                f"{model_name} requires unavailable features: "
                + ", ".join(missing)
            )

    X_gdp = candidate[
        gdp_model_features
    ].copy().astype(float)

    X_stagflation = candidate[
        stagflation_model_features
    ].copy().astype(float)

    X_slowdown = candidate[
        slowdown_model_features
    ].copy().astype(float)

    return (
        X_gdp,
        X_stagflation,
        X_slowdown,
        current_row,
        country_data
    )


try:

    (
        X_gdp,
        X_stagflation,
        X_slowdown,
        current_row,
        country_data
    ) = create_model_inputs(selected_country)

except Exception as error:

    st.error(
        f"Feature preparation failed: {error}"
    )

    st.stop()


current_year = int(current_row["Year"])
forecast_year = current_year + 1


# ============================================================
# 9. FORECASTS AND CLASSIFICATION SIGNALS
# ============================================================

# Inflation and unemployment use persistence forecasts.
baseline_inflation = float(current_row["Inflation"])

baseline_unemployment = float(
    current_row["Unemployment"]
)

# GDP growth uses XGBoost.
baseline_gdp = float(
    models["gdp"].predict(X_gdp)[0]
)

stagflation_probability = float(
    models["stagflation"].predict_proba(
        X_stagflation
    )[0, 1]
)

slowdown_probability = float(
    models["slowdown"].predict_proba(
        X_slowdown
    )[0, 1]
)

stagflation_alert = (
    stagflation_probability >= STAGFLATION_THRESHOLD
)

slowdown_alert = (
    slowdown_probability >= SLOWDOWN_THRESHOLD
)


# ============================================================
# 10. REDESIGNED COUNTRY OVERVIEW
# ============================================================

st.markdown(
    f"""
    <div class="country-banner">
        <div class="country-title">
            {selected_country}
        </div>
        <div class="country-subtitle">
            Country Economic Profile
        </div>
        <div>
            <span class="country-tag">
                📅 Latest data: {current_year}
            </span>
            <span class="country-tag">
                🔮 Forecast year: {forecast_year}
            </span>
            <span class="country-tag">
                🌍 Developing economy
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-heading">Economic Forecast Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Latest observed values and one-year-ahead model estimates.'
    '</div>',
    unsafe_allow_html=True
)

forecast_col1, forecast_col2, forecast_col3 = st.columns(3)

# Inflation card
with forecast_col1:

    st.markdown(
        f"""
        <div class="forecast-card">
            <div class="forecast-top">
                <div class="forecast-icon"
                     style="background:{LIGHT_ORANGE};">
                    📈
                </div>
                <div class="forecast-label">
                    INFLATION FORECAST
                </div>
            </div>
            <div class="forecast-value">
                {baseline_inflation:.2f}%
            </div>
            <div class="forecast-note">
                Persistence-based estimate
                <br>
                Forecast year: {forecast_year}
            </div>
            <div class="forecast-accent"
                 style="background:{ORANGE};">
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# GDP growth card
with forecast_col2:

    if baseline_gdp >= 0:
        gdp_icon = "📈"
        gdp_color = GREEN
        gdp_background = LIGHT_GREEN
        gdp_status = "Positive projected growth"
    else:
        gdp_icon = "📉"
        gdp_color = RED
        gdp_background = LIGHT_RED
        gdp_status = "Negative projected growth"

    st.markdown(
        f"""
        <div class="forecast-card">
            <div class="forecast-top">
                <div class="forecast-icon"
                     style="background:{gdp_background};">
                    {gdp_icon}
                </div>
                <div class="forecast-label">
                    GDP GROWTH FORECAST
                </div>
            </div>
            <div class="forecast-value">
                {baseline_gdp:.2f}%
            </div>
            <div class="forecast-note">
                XGBoost machine learning forecast
                <br>
                {gdp_status}
            </div>
            <div class="forecast-accent"
                 style="background:{gdp_color};">
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Unemployment card
with forecast_col3:

    st.markdown(
        f"""
        <div class="forecast-card">
            <div class="forecast-top">
                <div class="forecast-icon"
                     style="background:{LIGHT_BLUE};">
                    👥
                </div>
                <div class="forecast-label">
                    UNEMPLOYMENT FORECAST
                </div>
            </div>
            <div class="forecast-value">
                {baseline_unemployment:.2f}%
            </div>
            <div class="forecast-note">
                Persistence-based estimate
                <br>
                Forecast year: {forecast_year}
            </div>
            <div class="forecast-accent"
                 style="background:{BLUE};">
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 11. ECONOMIC RISK DASHBOARD
# ============================================================

st.divider()

st.markdown(
    '<div class="section-heading">Economic Risk Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Classifier-generated screening signals for potential '
    'macroeconomic risks.'
    '</div>',
    unsafe_allow_html=True
)

risk_col1, risk_col2 = st.columns(2)

with risk_col1:

    with st.container(border=True):

        st.markdown("### 🟠 Stagflation Risk")

        st.metric(
            "Model probability score",
            f"{stagflation_probability * 100:.1f}%"
        )

        st.progress(
            min(max(stagflation_probability, 0.0), 1.0)
        )

        if stagflation_alert:

            st.warning(
                "Potential stagflation signal detected."
            )

        else:

            st.success(
                "No stagflation signal at the selected threshold."
            )

        st.caption(
            f"Classification threshold: "
            f"{STAGFLATION_THRESHOLD * 100:.0f}%"
        )

with risk_col2:

    with st.container(border=True):

        st.markdown("### 🔵 Growth Slowdown Risk")

        st.metric(
            "Model probability score",
            f"{slowdown_probability * 100:.1f}%"
        )

        st.progress(
            min(max(slowdown_probability, 0.0), 1.0)
        )

        if slowdown_alert:

            st.warning(
                "Potential growth slowdown signal detected."
            )

        else:

            st.success(
                "No slowdown signal at the selected threshold."
            )

        st.caption(
            f"Classification threshold: "
            f"{SLOWDOWN_THRESHOLD * 100:.0f}%"
        )

st.caption(
    "These are classifier-generated scores, not guaranteed event "
    "probabilities. Both classifiers have substantial false-positive "
    "rates in held-out testing. Signals should be treated as "
    "preliminary screening indicators."
)


# ============================================================
# 12. HISTORICAL ECONOMIC PERFORMANCE
# ============================================================

st.divider()

st.markdown(
    '<div class="section-heading">Historical Economic Performance</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Explore how the three macroeconomic indicators have evolved '
    'over time.'
    '</div>',
    unsafe_allow_html=True
)

history = country_data.sort_values("Year").copy()

history_fig = go.Figure()

history_fig.add_trace(
    go.Scatter(
        x=history["Year"],
        y=history["Inflation"],
        name="Inflation",
        mode="lines+markers",
        line=dict(color=ORANGE, width=3),
        marker=dict(size=5),
        hovertemplate="%{y:.2f}%<extra>Inflation</extra>"
    )
)

history_fig.add_trace(
    go.Scatter(
        x=history["Year"],
        y=history["GDP_growth"],
        name="GDP Growth",
        mode="lines+markers",
        line=dict(color=GREEN, width=3),
        marker=dict(size=5),
        hovertemplate="%{y:.2f}%<extra>GDP Growth</extra>"
    )
)

history_fig.add_trace(
    go.Scatter(
        x=history["Year"],
        y=history["Unemployment"],
        name="Unemployment",
        mode="lines+markers",
        line=dict(color=BLUE, width=3),
        marker=dict(size=5),
        hovertemplate="%{y:.2f}%<extra>Unemployment</extra>"
    )
)

history_fig.update_layout(
    title="Macroeconomic Indicators Over Time",
    template="plotly_white",
    height=430,
    hovermode="x unified",
    xaxis_title="Year",
    yaxis_title="Percentage (%)",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    margin=dict(l=20, r=20, t=75, b=20),
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(color=BLACK),
    xaxis=dict(showgrid=False),
    yaxis=dict(gridcolor="#EDF1F3")
)

st.plotly_chart(
    history_fig,
    width="stretch"
)

st.caption(
    "Historical values are displayed on the same percentage scale. "
    "Differences in magnitude may affect visual comparison."
)


# ============================================================
# 13. POLICY ALLOCATION SIMULATOR
# ============================================================

st.divider()

st.markdown(
    '<div class="section-heading">🎛️ Policy Allocation Simulator</div>',
    unsafe_allow_html=True
)

st.markdown(
    "Allocate 100 hypothetical policy units across five economic "
    "policy areas."
)

st.caption(
    "Policy units represent hypothetical policy intensity, "
    "not actual money or government budget percentages."
)

defaults = {
    "education_units": 20,
    "monetary_units": 20,
    "infrastructure_units": 20,
    "healthcare_units": 20
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value

# Keep allocations valid when slider limits change.
st.session_state["education_units"] = min(
    max(st.session_state["education_units"], 0), 100
)

remaining_1 = 100 - st.session_state["education_units"]

st.session_state["monetary_units"] = min(
    max(st.session_state["monetary_units"], 0), remaining_1
)

remaining_2 = (
    remaining_1 - st.session_state["monetary_units"]
)

st.session_state["infrastructure_units"] = min(
    max(st.session_state["infrastructure_units"], 0), remaining_2
)

remaining_3 = (
    remaining_2 - st.session_state["infrastructure_units"]
)

st.session_state["healthcare_units"] = min(
    max(st.session_state["healthcare_units"], 0), remaining_3
)

st.markdown("### Adjust your policy priorities")

alloc_col1, alloc_col2 = st.columns(2)

with alloc_col1:

    with st.container(border=True):

        st.markdown("#### 🟢 Education")

        education = st.slider(
            "Education units",
            0,
            100,
            key="education_units"
        )

    with st.container(border=True):

        st.markdown("#### 🔵 Interest-rate tightening")

        monetary = st.slider(
            "Interest-rate tightening units",
            0,
            100 - education,
            key="monetary_units"
        )

    remaining_2 = 100 - education - monetary

    with st.container(border=True):

        st.markdown("#### 🟠 Infrastructure")

        infrastructure = st.slider(
            "Infrastructure units",
            0,
            remaining_2,
            key="infrastructure_units"
        )

with alloc_col2:

    remaining_3 = (
        100 - education - monetary - infrastructure
    )

    with st.container(border=True):

        st.markdown("#### 🟡 Healthcare")

        healthcare = st.slider(
            "Healthcare units",
            0,
            remaining_3,
            key="healthcare_units"
        )

    business_loans = (
        100
        - education
        - monetary
        - infrastructure
        - healthcare
    )

    with st.container(border=True):

        st.markdown("#### 🟠 Business loans")

        st.metric(
            "Automatically allocated units",
            f"{business_loans}/100"
        )

        st.caption(
            "Business loans receive the remaining policy units."
        )

allocations = {
    "Education": education,
    "Interest-rate tightening": monetary,
    "Infrastructure": infrastructure,
    "Healthcare": healthcare,
    "Business loans": business_loans
}

allocation_df = pd.DataFrame({
    "Policy Area": list(allocations.keys()),
    "Policy Units": list(allocations.values())
})


# ============================================================
# 14. ALLOCATION SUMMARY AND CHART
# ============================================================

st.markdown("### Your Allocation Summary")

total_allocated = sum(allocations.values())

summary_col1, summary_col2 = st.columns([1, 2])

with summary_col1:

    st.metric(
        "Total Allocated",
        f"{total_allocated}/100"
    )

    st.dataframe(
        allocation_df,
        hide_index=True,
        width="stretch"
    )

with summary_col2:

    allocation_fig = go.Figure(
        data=[
            go.Pie(
                labels=list(allocations.keys()),
                values=list(allocations.values()),
                hole=0.57,
                marker=dict(
                    colors=[
                        GREEN,
                        BLUE,
                        ORANGE,
                        YELLOW,
                        RED
                    ],
                    line=dict(
                        color="white",
                        width=3
                    )
                ),
                textinfo="label+percent",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Units: %{value}<br>"
                    "Share: %{percent}"
                    "<extra></extra>"
                )
            )
        ]
    )

    allocation_fig.update_layout(
        title="Policy Allocation Distribution",
        template="plotly_white",
        height=370,
        showlegend=False,
        margin=dict(l=15, r=15, t=55, b=15),
        font=dict(color=BLACK)
    )

    st.plotly_chart(
        allocation_fig,
        width="stretch"
    )


# ============================================================
# 15. HYPOTHETICAL POLICY ASSUMPTIONS
# ============================================================

policy_effects = {

    "Education": {
        "Inflation": -0.05,
        "GDP Growth": 0.50,
        "Unemployment": -0.20
    },

    "Interest-rate tightening": {
        "Inflation": -1.20,
        "GDP Growth": -0.70,
        "Unemployment": 0.15
    },

    "Infrastructure": {
        "Inflation": 0.15,
        "GDP Growth": 1.00,
        "Unemployment": -0.30
    },

    "Healthcare": {
        "Inflation": 0.05,
        "GDP Growth": 0.35,
        "Unemployment": -0.15
    },

    "Business loans": {
        "Inflation": 0.30,
        "GDP Growth": 0.80,
        "Unemployment": -0.40
    }
}


def calculate_policy_impact():

    impact = {
        "Inflation": 0.0,
        "GDP Growth": 0.0,
        "Unemployment": 0.0
    }

    for policy, units in allocations.items():

        share = units / 100

        for indicator in impact:

            impact[indicator] += (
                share *
                policy_effects[policy][indicator]
            )

    return impact


policy_impact = calculate_policy_impact()


# ============================================================
# 16. SCENARIO FORECASTS
# ============================================================

scenario_inflation = (
    baseline_inflation +
    policy_impact["Inflation"]
)

scenario_gdp = (
    baseline_gdp +
    policy_impact["GDP Growth"]
)

scenario_unemployment = (
    baseline_unemployment +
    policy_impact["Unemployment"]
)


# ============================================================
# 17. BASELINE VS POLICY SCENARIO
# ============================================================

st.divider()

st.markdown(
    '<div class="section-heading">📊 Policy Scenario Results</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Compare the original forecasts with your hypothetical '
    'policy-adjusted scenario.'
    '</div>',
    unsafe_allow_html=True
)

result_col1, result_col2, result_col3 = st.columns(3)

with result_col1:

    st.metric(
        "Scenario Inflation",
        f"{scenario_inflation:.2f}%",
        delta=f"{policy_impact['Inflation']:+.2f} pp",
        delta_color="inverse"
    )

with result_col2:

    st.metric(
        "Scenario GDP Growth",
        f"{scenario_gdp:.2f}%",
        delta=f"{policy_impact['GDP Growth']:+.2f} pp"
    )

with result_col3:

    st.metric(
        "Scenario Unemployment",
        f"{scenario_unemployment:.2f}%",
        delta=f"{policy_impact['Unemployment']:+.2f} pp",
        delta_color="inverse"
    )


# ============================================================
# 18. COMPARISON VISUALIZATION
# ============================================================

comparison = pd.DataFrame({

    "Indicator": [
        "Inflation",
        "GDP Growth",
        "Unemployment"
    ],

    "Baseline Forecast": [
        baseline_inflation,
        baseline_gdp,
        baseline_unemployment
    ],

    "Policy Scenario": [
        scenario_inflation,
        scenario_gdp,
        scenario_unemployment
    ]
})

comparison_fig = go.Figure()

comparison_fig.add_trace(
    go.Bar(
        name="Baseline Forecast",
        x=comparison["Indicator"],
        y=comparison["Baseline Forecast"],
        marker_color=BLUE
    )
)

comparison_fig.add_trace(
    go.Bar(
        name="Policy Scenario",
        x=comparison["Indicator"],
        y=comparison["Policy Scenario"],
        marker_color=GREEN
    )
)

comparison_fig.update_layout(
    title="Baseline Forecast vs Policy Scenario",
    template="plotly_white",
    barmode="group",
    yaxis_title="Percentage (%)",
    height=430,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    margin=dict(l=20, r=20, t=75, b=20),
    font=dict(color=BLACK),
    yaxis=dict(gridcolor="#EDF1F3"),
    xaxis=dict(showgrid=False)
)

st.plotly_chart(
    comparison_fig,
    width="stretch"
)


# ============================================================
# 19. POLICY IMPACT BREAKDOWN
# ============================================================

st.subheader("Policy Impact Breakdown")

impact_df = pd.DataFrame({
    "Economic Indicator": [
        "Inflation",
        "GDP Growth",
        "Unemployment"
    ],

    "Hypothetical Change (percentage points)": [
        policy_impact["Inflation"],
        policy_impact["GDP Growth"],
        policy_impact["Unemployment"]
    ]
})

st.dataframe(
    impact_df,
    hide_index=True,
    width="stretch"
)


# ============================================================
# 20. METHODOLOGY AND LIMITATIONS
# ============================================================

with st.expander(
    "📘 Methodology, assumptions and limitations"
):

    st.markdown("### Forecasting models")

    st.write(
        "GDP growth is forecast using the trained XGBoost model. "
        "Inflation and unemployment use persistence-based estimates."
    )

    st.write(
        "Stagflation is classified using the final expanded-feature "
        "Logistic Regression model, trained on development data "
        "covering 2004–2021 and evaluated on the held-out "
        "2022–2024 test period."
    )

    st.write(
        "Growth slowdown is classified using the final original-feature "
        "Logistic Regression model, trained on development data "
        "covering 2004–2021 and evaluated on the held-out "
        "2022–2024 test period."
    )

    st.markdown("### Classification performance")

    st.write(
        "**Stagflation classifier:** Test accuracy was 70.83%, "
        "precision was 16.67%, recall was 47.06%, and F1-score "
        "was 24.62%. ROC-AUC was 0.7304 and PR-AUC was 0.3664. "
        "The model detected 8 of the 17 observed stagflation events."
    )

    st.write(
        "**Growth slowdown classifier:** Test accuracy was 46.43%, "
        "precision was 25.83%, recall was 96.88%, and F1-score "
        "was 40.79%. ROC-AUC was 0.8132 and PR-AUC was 0.5744. "
        "The model detected 31 of the 32 observed slowdown events."
    )

    st.write(
        "The stagflation threshold is 0.47, while the growth "
        "slowdown threshold is 0.30. These thresholds were fixed "
        "before final held-out testing."
    )

    st.write(
        "Both classifiers produce false positives. The slowdown "
        "classifier prioritizes detecting potential events, resulting "
        "in many false alarms. The stagflation classifier has limited "
        "event-detection performance. Neither should be interpreted "
        "as a definitive prediction."
    )

    st.markdown("### Policy assumptions")

    st.write(
        "The policy coefficients are illustrative assumptions. "
        "They are not estimated using regression, causal inference, "
        "or experimental policy data."
    )

    st.write(
        "Each coefficient represents the hypothetical "
        "percentage-point change associated with allocating "
        "all 100 policy units to that single policy area."
    )

    st.write(
        "When policy units are distributed across several areas, "
        "their assumed effects are combined proportionally."
    )

    st.markdown("### Limitations")

    st.write(
        "Education and healthcare may have longer-term effects "
        "that are not fully represented by this one-year scenario."
    )

    st.write(
        "The scenario does not model interactions, implementation "
        "delays, fiscal constraints, or country-specific policy "
        "transmission mechanisms."
    )

    st.write(
        "Risk classifier probabilities are baseline model outputs "
        "and are not recalculated after hypothetical policy changes."
    )

    st.write(
        "The classification models were evaluated on a limited "
        "three-year held-out period. Their performance may change "
        "across countries and economic conditions."
    )

    st.markdown("### Illustrative policy coefficients")

    assumptions_df = pd.DataFrame(policy_effects).T

    st.dataframe(
        assumptions_df,
        width="stretch"
    )


# ============================================================
# 21. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        padding: 12px 5px 20px 5px;
        color:#73808D;
        font-size:12px;
    ">
        <b style="color:#20252B;">EcoGov_56</b>
        <br>
        Academic Economic Forecasting and Hypothetical
        Policy Simulation Project
        <br>
        Exploring economic outlooks across 56 developing countries
    </div>
    """,
    unsafe_allow_html=True
)
