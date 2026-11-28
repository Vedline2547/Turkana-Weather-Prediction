
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Turkana Rainfall",
    page_icon="🌧️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "turkana_monthly_model_data.csv"
)

FEATURES = [
    "month",
    "rainfall_lag_1",
    "rainfall_lag_2",
    "rainfall_lag_3",
    "rainfall_lag_12",
    "rainfall_rolling_3"
]

TARGET = "rainfall_mm"

MONTHS = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December"
}


# =========================================================
# APPLICATION STYLING
# =========================================================

st.markdown("""
<style>

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #111827;
    }

    [data-testid="stHeader"] {
        background-color: #111827;
    }

    [data-testid="stSidebar"] {
        background-color: #1F2937;
    }

    h1, h2, h3 {
        color: #F9FAFB !important;
    }

    p, label, li {
        color: #D1D5DB;
    }

    .welcome-text {
        color: #D1D5DB;
        font-size: 17px;
        line-height: 1.6;
    }

    .rainfall-card {
        background-color: #1E3A5F;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #31577C;
        margin-bottom: 15px;
    }

    .rainfall-value {
        color: #60A5FA;
        font-size: 34px;
        font-weight: 700;
    }

    .rainfall-label {
        color: #D1D5DB;
        font-size: 15px;
        margin-top: 5px;
    }

    div[data-testid="stMetric"] {
        background-color: #1F2937;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #374151;
    }

    div[data-testid="stMetricLabel"] {
        color: #D1D5DB;
    }

    div[data-testid="stMetricValue"] {
        color: #60A5FA;
    }

    div.stButton > button {
        background-color: #2563EB;
        color: white;
        border-radius: 9px;
        border: none;
        min-height: 45px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #1D4ED8;
        color: white;
    }

    [data-testid="stDownloadButton"] button {
        background-color: #1E3A5F;
        color: #FFFFFF;
        border: 1px solid #31577C;
        border-radius: 9px;
    }

    [data-testid="stRadio"] label {
        color: #E5E7EB !important;
    }

    [data-testid="stSelectbox"] label,
    [data-testid="stNumberInput"] label {
        color: #E5E7EB !important;
    }

    .stAlert {
        background-color: #1F2937;
        color: #E5E7EB;
    }

    hr {
        border-color: #374151;
    }

    @media (max-width: 640px) {

        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .rainfall-value {
            font-size: 29px;
        }

    }

</style>
""", unsafe_allow_html=True)


# =========================================================
# CHART STYLING
# =========================================================

def style_chart(fig, height=380):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        font=dict(
            color="#E5E7EB",
            size=13
        ),
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        margin=dict(
            l=15,
            r=15,
            t=55,
            b=35
        ),
        xaxis=dict(
            title_font=dict(color="#E5E7EB"),
            tickfont=dict(color="#E5E7EB"),
            gridcolor="rgba(255,255,255,0.12)",
            zerolinecolor="rgba(255,255,255,0.2)"
        ),
        yaxis=dict(
            title_font=dict(color="#E5E7EB"),
            tickfont=dict(color="#E5E7EB"),
            gridcolor="rgba(255,255,255,0.12)",
            zerolinecolor="rgba(255,255,255,0.2)"
        ),
        legend=dict(
            font=dict(color="#E5E7EB")
        )
    )

    return fig


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Monthly dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET, "year"]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in monthly dataset: {missing}"
        )

    df = df.copy()

    for column in required:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=required
    )

    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)

    if not df["month"].between(1, 12).all():

        raise ValueError(
            "Invalid month values found in the dataset."
        )

    if (df[TARGET] < 0).any():

        raise ValueError(
            "Negative rainfall values were found in the dataset."
        )

    df = df.sort_values(
        ["year", "month"]
    ).reset_index(drop=True)

    if df.duplicated(["year", "month"]).any():

        raise ValueError(
            "Duplicate year/month observations were found."
        )

    return df


# =========================================================
# MODEL TRAINING AND EVALUATION
# =========================================================

@st.cache_resource
def train_model():

    df = load_data()

    if len(df) < 30:

        raise ValueError(
            "Insufficient monthly observations to train the model."
        )

    X = df[FEATURES]
    y = df[TARGET]

    split = int(len(df) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(
            y_test,
            predictions
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        ),

        "R2": r2_score(
            y_test,
            predictions
        )
    }

    evaluation = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": predictions,
        "Year": df.iloc[split:]["year"].values,
        "Month": df.iloc[split:]["month"].values
    })

    return model, metrics, evaluation


# =========================================================
# FORECAST GENERATION
# =========================================================

def generate_forecast(model, df, forecast_year):

    history = df.sort_values(
        ["year", "month"]
    ).copy()

    latest_year = int(
        history["year"].max()
    )

    if forecast_year <= latest_year:

        raise ValueError(
            f"Choose a forecast year after {latest_year}."
        )

    rainfall_history = history[
        TARGET
    ].tolist()

    forecasts = []

    # Generate forecasts sequentially from the year
    # immediately after the last historical observation.

    # For later years, intermediate predictions are generated
    # to construct the rainfall history needed by the target year.

    for year in range(
        latest_year + 1,
        forecast_year + 1
    ):

        yearly_forecasts = []

        for month in range(1, 13):

            if len(rainfall_history) < 12:

                raise ValueError(
                    "At least 12 months of rainfall history "
                    "are required."
                )

            lag_1 = rainfall_history[-1]
            lag_2 = rainfall_history[-2]
            lag_3 = rainfall_history[-3]
            lag_12 = rainfall_history[-12]

            rolling_3 = np.mean(
                rainfall_history[-3:]
            )

            input_data = pd.DataFrame([{
                "month": month,
                "rainfall_lag_1": lag_1,
                "rainfall_lag_2": lag_2,
                "rainfall_lag_3": lag_3,
                "rainfall_lag_12": lag_12,
                "rainfall_rolling_3": rolling_3
            }])

            prediction = float(
                model.predict(
                    input_data[FEATURES]
                )[0]
            )

            prediction = max(
                0,
                prediction
            )

            rainfall_history.append(
                prediction
            )

            yearly_forecasts.append({
                "Year": year,
                "Month": month,
                "Month Name": MONTHS[month],
                "Predicted Rainfall (mm)": round(
                    prediction,
                    2
                )
            })

        if year == forecast_year:

            forecasts = yearly_forecasts

    return pd.DataFrame(forecasts)


# =========================================================
# HISTORICAL DATA
# =========================================================

def get_historical_data(df):

    return (
        df.groupby("month")[TARGET]
        .mean()
        .reindex(range(1, 13))
        .reset_index()
        .rename(columns={
            "month": "Month",
            TARGET: "Average Rainfall"
        })
    )


def month_name(month):

    return MONTHS[int(month)]


# =========================================================
# APPLICATION INITIALIZATION
# =========================================================

try:

    df = load_data()

    model, metrics, evaluation = train_model()

except Exception as e:

    st.error(
        f"The application could not start: {e}"
    )

    st.info(
        "Please check that the rainfall dataset is available "
        "and contains the required columns."
    )

    st.stop()


latest_year = int(
    df["year"].max()
)

next_year = latest_year + 1


# =========================================================
# NAVIGATION
# =========================================================

st.title("🌧️ Turkana Rainfall Information")

st.markdown(
    '<p class="welcome-text">'
    'Rainfall estimates and historical rainfall information '
    'for Turkana County, Kenya.'
    '</p>',
    unsafe_allow_html=True
)

page = st.radio(
    "Choose a section",
    [
        "Home",
        "Monthly Forecast",
        "Past Rainfall",
        "About"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# =========================================================
# HOME
# =========================================================

if page == "Home":

    st.header("Rainfall Outlook")

    st.write(
        f"Here is the estimated rainfall outlook for {next_year}."
    )

    forecast = generate_forecast(
        model,
        df,
        next_year
    )

    annual_prediction = forecast[
        "Predicted Rainfall (mm)"
    ].sum()

    historical_annual = (
        df.groupby("year")[TARGET]
        .sum()
    )

    average_annual = historical_annual.mean()

    st.markdown(f"""
    <div class="rainfall-card">
        <div class="rainfall-value">
            {annual_prediction:.1f} mm
        </div>
        <div class="rainfall-label">
            Estimated total rainfall for {next_year}
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Historical yearly average",
            f"{average_annual:.1f} mm"
        )

    with col2:

        highest_month = forecast.loc[
            forecast["Predicted Rainfall (mm)"].idxmax()
        ]

        st.metric(
            "Highest estimated rainfall",
            highest_month["Month Name"]
        )

    st.subheader(
        f"Expected Rainfall by Month – {next_year}"
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=forecast["Month Name"],
        y=forecast["Predicted Rainfall (mm)"],
        name="Estimated Rainfall",
        marker_color="#2196F3",
        hovertemplate=(
            "%{x}<br>%{y:.1f} mm<extra></extra>"
        )
    ))

    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Rainfall (mm)",
        showlegend=False
    )

    style_chart(fig)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Monthly Outlook")

    highest = forecast.loc[
        forecast["Predicted Rainfall (mm)"].idxmax()
    ]

    lowest = forecast.loc[
        forecast["Predicted Rainfall (mm)"].idxmin()
    ]

    st.write(
        f"**Highest estimate:** {highest['Month Name']} "
        f"({highest['Predicted Rainfall (mm)']:.1f} mm)"
    )

    st.write(
        f"**Lowest estimate:** {lowest['Month Name']} "
        f"({lowest['Predicted Rainfall (mm)']:.1f} mm)"
    )

    st.info(
        "These figures are model-generated estimates. "
        "Actual rainfall may be different."
    )


# =========================================================
# MONTHLY FORECAST
# =========================================================

elif page == "Monthly Forecast":

    st.header("Check a Month")

    st.write(
        "Choose a year and month to see its estimated rainfall."
    )

    col1, col2 = st.columns(2)

    with col1:

        forecast_year = st.number_input(
            "Choose year",
            min_value=next_year,
            max_value=latest_year + 10,
            value=next_year,
            step=1
        )

    with col2:

        selected_month = st.selectbox(
            "Choose month",
            range(1, 13),
            format_func=month_name
        )

    if st.button(
        "Show Rainfall Estimate",
        type="primary",
        use_container_width=True
    ):

        try:

            forecast = generate_forecast(
                model,
                df,
                int(forecast_year)
            )

            selected = forecast[
                forecast["Month"] == selected_month
            ].iloc[0]

            rainfall = selected[
                "Predicted Rainfall (mm)"
            ]

            historical = df[
                df["month"] == selected_month
            ][TARGET].mean()

            st.divider()

            st.subheader(
                f"{month_name(selected_month)} {forecast_year}"
            )

            st.markdown(f"""
            <div class="rainfall-card">
                <div class="rainfall-value">
                    {rainfall:.1f} mm
                </div>
                <div class="rainfall-label">
                    Estimated rainfall for this month
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.write(
                f"Historical average for "
                f"{month_name(selected_month)}: "
                f"**{historical:.1f} mm**"
            )

            difference = rainfall - historical

            if difference > 0:

                st.write(
                    f"The estimate is {abs(difference):.1f} mm "
                    "above the historical monthly average."
                )

            elif difference < 0:

                st.write(
                    f"The estimate is {abs(difference):.1f} mm "
                    "below the historical monthly average."
                )

            else:

                st.write(
                    "The estimate is equal to the historical "
                    "monthly average."
                )

            st.divider()

            st.subheader(
                f"All Months in {forecast_year}"
            )

            fig = px.bar(
                forecast,
                x="Month Name",
                y="Predicted Rainfall (mm)",
                category_orders={
                    "Month Name": [
                        month_name(m)
                        for m in range(1, 13)
                    ]
                }
            )

            fig.update_layout(
                xaxis_title="Month",
                yaxis_title="Rainfall (mm)",
                showlegend=False
            )

            fig.update_traces(
                marker_color="#2196F3"
            )

            style_chart(fig)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.download_button(
                "Download Monthly Forecast",
                forecast.to_csv(index=False),
                file_name=(
                    f"turkana_forecast_{forecast_year}.csv"
                ),
                mime="text/csv"
            )

        except Exception as e:

            st.error(
                f"Could not generate the forecast: {e}"
            )


# =========================================================
# PAST RAINFALL
# =========================================================

elif page == "Past Rainfall":

    st.header("Past Rainfall")

    st.write(
        "Explore rainfall recorded in previous years "
        "and the usual rainfall patterns across the months."
    )

    annual = (
        df.groupby("year")[TARGET]
        .sum()
        .reset_index()
    )

    fig = px.line(
        annual,
        x="year",
        y=TARGET,
        markers=True,
        title="Rainfall Recorded Each Year"
    )

    fig.update_layout(
        xaxis_title="Year",
        yaxis_title="Total Rainfall (mm)"
    )

    style_chart(fig)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Average Rainfall by Month")

    monthly = get_historical_data(df)

    monthly["Month Name"] = monthly[
        "Month"
    ].map(MONTHS)

    fig = px.bar(
        monthly,
        x="Month Name",
        y="Average Rainfall",
        category_orders={
            "Month Name": [
                month_name(m)
                for m in range(1, 13)
            ]
        }
    )

    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Average Rainfall (mm)",
        showlegend=False
    )

    fig.update_traces(
        marker_color="#2196F3"
    )

    style_chart(fig)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Historical Rainfall Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average monthly rainfall",
        f"{df[TARGET].mean():.1f} mm"
    )

    col2.metric(
        "Highest monthly record",
        f"{df[TARGET].max():.1f} mm"
    )

    col3.metric(
        "Lowest monthly record",
        f"{df[TARGET].min():.1f} mm"
    )

    st.download_button(
        "Download Historical Rainfall Data",
        df.to_csv(index=False),
        file_name="turkana_historical_rainfall.csv",
        mime="text/csv"
    )


# =========================================================
# ABOUT
# =========================================================

elif page == "About":

    st.header("About This Service")

    st.write("""
    This rainfall information service provides estimated
    monthly rainfall for Turkana County, Kenya.

    It also allows people to explore rainfall recorded in
    previous years.
    """)

    st.subheader("How does it work?")

    st.write("""
    The system studies historical rainfall patterns and uses
    them to estimate rainfall in future months.

    It considers:
    """)

    st.markdown("""
    - The month of the year.
    - Rainfall recorded in recent months.
    - Rainfall recorded during the same period in previous years.
    - Recent average rainfall patterns.
    """)

    st.subheader("Important information")

    st.markdown("""
    - Rainfall estimates are not guaranteed.
    - Actual rainfall may be higher or lower than predicted.
    - Rainfall can vary across different parts of Turkana County.
    - Longer-term forecasts rely increasingly on earlier model estimates.
    - This service is not an official weather warning system.
    """)

    st.subheader("Data coverage")

    st.write(
        f"Historical records available: "
        f"**{df['year'].min()} – {df['year'].max()}**"
    )

    st.write(
        f"Monthly observations: **{len(df):,}**"
    )

    st.info(
        "For urgent weather updates and official warnings, "
        "please follow information from the relevant "
        "weather authorities."
    )

    st.caption(
        "Turkana Rainfall Information Service"
    )
