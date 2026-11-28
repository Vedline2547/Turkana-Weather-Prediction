# Turkana Rainfall Forecasting System

A machine learning-based rainfall forecasting application designed to provide accessible monthly rainfall estimates for Turkana County, Kenya.

## Overview

The Turkana Rainfall Forecasting System uses historical rainfall data and machine learning to estimate future rainfall patterns. It presents forecasts through a simple, interactive Streamlit dashboard designed to make rainfall information easier to understand and use.

The project aims to support local communities and other stakeholders with accessible rainfall information for planning and decision-making.

## Key Features

- **Monthly Rainfall Forecasting:** Estimate rainfall for individual months and future years.
- **Annual Rainfall Outlook:** View estimated total rainfall and monthly rainfall patterns.
- **Historical Rainfall Analysis:** Explore past rainfall trends and monthly averages.
- **Climate Analysis:** Examine seasonal climate patterns and climate-related statistical significance.
- **Interactive Dashboard:** Access forecasts and historical information through a simple Streamlit interface.
- **Data Export:** Download forecast and historical rainfall information.

## Machine Learning Approach

The monthly forecasting system uses a **Random Forest Regressor** trained on historical rainfall observations and rainfall-derived features.

The model uses:

- Month
- Previous month's rainfall (lag 1)
- Rainfall from two months earlier (lag 2)
- Rainfall from three months earlier (lag 3)
- Rainfall from the same month in the previous year (lag 12)
- Three-month rolling average rainfall

The forecasting process uses recursive predictions, where each predicted monthly rainfall value contributes to the features used for subsequent months.

Additional model development and climate analysis scripts are included in the `src/` directory.

## Project Structure

```text
turkana-rainfall-forecasting/
│
├── app.py
│
├── data/
│   └── processed/
│       └── turkana_monthly_model_data.csv
│
├── models/
│   └── turkana_dmi_model.pkl
│
├── src/
│   ├── seasonal_climate_analysis.py
│   ├── test_climate_significance.py
│   ├── train_final_model.py
│   ├── train_monthly_model.py
│   ├── verify_coverage.py
│   └── xgboost_model.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The structure above describes the main project files. Update it if your actual repository contains additional or differently named files.*

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Vedline2547/Turkana-Weather-Prediction.git
cd Turkana-Weather-Prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Plotly
- Matplotlib / Seaborn

## Important Notes

- Forecasts are model-generated estimates based on historical rainfall patterns.
- Predictions should not be interpreted as guaranteed rainfall outcomes or official meteorological warnings.
- Forecast performance should be assessed against observed rainfall as new data becomes available.
- The system is intended to support planning and should be used alongside local observations and official weather information.

## Future Improvements

- Expand historical climate data coverage.
- Evaluate forecasts against observed rainfall over time.
- Improve model performance through further experimentation.
- Incorporate additional climate variables where justified.
- Introduce Kiswahili and Turkana language support.
- Improve accessibility for mobile users and local communities.

## Project Purpose

This project explores how machine learning can be applied to climate data to develop accessible forecasting tools for communities in climate-sensitive regions.

**Developed as a rainfall forecasting project focused on Turkana County, Kenya.**
