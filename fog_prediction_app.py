import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import pickle
import os

st.set_page_config(page_title="Delhi Fog Prediction App", layout="wide")

st.title("Delhi Fog Prediction App")
st.markdown("Enter weather data for Safdarjung, Delhi, to predict fog conditions for a specified date range.")

model_dir = r"C:\Users\35515\Desktop\Fog_Prediction_App"
try:
    with open(os.path.join(model_dir, "model_XGBoost.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(model_dir, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(model_dir, "imputer.pkl"), "rb") as f:
        imputer = pickle.load(f)
    with open(os.path.join(model_dir, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    with open(os.path.join(model_dir, "model_features.pkl"), "rb") as f:
        model_features = pickle.load(f)
    st.success("Model and preprocessing objects loaded successfully!")
except Exception as e:
    st.error(f"Error loading model or preprocessing objects: {e}")
    st.stop()

def compute_derived_features(df):
    if "Safdarjung_Direction_00UTC" in df.columns and "Safdarjung_Direction_15UTC" in df.columns:
        df["WindDir_Favourable"] = (
            df["Safdarjung_Direction_00UTC"].between(270, 340) |
            df["Safdarjung_Direction_15UTC"].between(270, 340)
        ).astype(int)
    if "Safdarjung_Speed_00UTC" in df.columns:
        df["WindSpeed_Favourable"] = (df["Safdarjung_Speed_00UTC"] <= 2).astype(int)
    if "Safdarjung_RH_1730" in df.columns and "Safdarjung_RH_2030" in df.columns:
        df["RH_Change_Favourable"] = (abs(df["Safdarjung_RH_1730"] - df["Safdarjung_RH_2030"]) > 20).astype(int)
    if "WD_Latitude" in df.columns and "WD_Longitude" in df.columns:
        df["WD_Favourable"] = (
            (df["WD_Longitude"] > 77) & (abs(df["WD_Latitude"] - 30) <= 2)
        ).astype(int)
    if "Safdarjung_DBT_00UTC" in df.columns and "Safdarjung_DPT_00UTC" in df.columns:
        df["Temp_DewPoint_Diff_00UTC"] = df["Safdarjung_DBT_00UTC"] - df["Safdarjung_DPT_00UTC"]
    return df

def plot_digital_forecast_screen(forecast_df, vis_max=2000):
    vis_map = {
        "Very dense": 0,
        "Dense": 200,
        "Moderate": 500,
        "Shallow": 1000,
        "No fog": 2000
    }
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(forecast_df['Date'].astype(str), forecast_df['Predicted_Fog'].map(vis_map), color='skyblue')
    ax.set_ylim(0, vis_max)
    ax.set_ylabel("Visibility (m)")
    ax.set_title("Fog Forecast Digital Screen")
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    return fig

st.subheader("Enter Forecast Date Range")
col1, col2 = st.columns(2)
with col1:
    start_date = st.date_input("Start Date", value=datetime(2025, 9, 29))
with col2:
    end_date = st.date_input("End Date", value=datetime(2025, 10, 3))

if start_date > end_date:
    st.error("End date must be after start date.")
    st.stop()

if 'weather_data' not in st.session_state:
    st.session_state.weather_data = []

st.subheader("Enter Weather Data")
num_days = (end_date - start_date).days + 1
weather_data = []

valid_aqi_categories = ['No fog', 'Shallow', 'Moderate', 'Dense', 'Very dense']
valid_pollutants = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'Unknown']

for i in range(num_days):
    day = start_date + timedelta(days=i)
    st.markdown(f"### Weather Data for {day.strftime('%Y-%m-%d')}")
    data = {'Date': pd.to_datetime(day)}
    
    with st.expander(f"Input for {day.strftime('%Y-%m-%d')}", expanded=(i == 0)):
        for feature in model_features:
            if feature in ['Month', 'Day', 'DayOfYear', 'Weekday', 'Temp_DewPoint_Diff_00UTC',
                          'WindDir_Favourable', 'WindSpeed_Favourable', 'RH_Change_Favourable', 'WD_Favourable']:
                continue
            elif feature == 'AQI_missing':
                data[feature] = 0
            elif feature == 'AQI_Category':
                data[feature] = st.selectbox(f"{feature} for {day.strftime('%Y-%m-%d')}",
                                            options=valid_aqi_categories, key=f"{feature}_{day}")
            elif feature in ['Primary_Pollutant', 'Secondary_Pollutant']:
                data[feature] = st.selectbox(f"{feature} for {day.strftime('%Y-%m-%d')}",
                                            options=valid_pollutants, key=f"{feature}_{day}")
            else:
                if feature == 'WD_Latitude':
                    data[feature] = st.number_input(f"{feature} (28.0–40.0) for {day.strftime('%Y-%m-%d')}",
                                                  min_value=28.0, max_value=40.0, value=30.0, step=0.1, key=f"{feature}_{day}")
                elif feature == 'WD_Longitude':
                    data[feature] = st.number_input(f"{feature} (70.0–80.0) for {day.strftime('%Y-%m-%d')}",
                                                  min_value=70.0, max_value=80.0, value=77.0, step=0.1, key=f"{feature}_{day}")
                else:
                    data[feature] = st.number_input(f"{feature} for {day.strftime('%Y-%m-%d')}",
                                                  value=0.0, step=0.1, key=f"{feature}_{day}")
        weather_data.append(data)

def safe_label_transform(series, label_encoder, fallback_label):
    valid_labels = set(label_encoder.classes_)
    transformed = []
    for item in series:
        if item in valid_labels:
            transformed.append(item)
        else:
            transformed.append(fallback_label)
    return label_encoder.transform(transformed)

if st.button("Predict Fog"):
    forecast_df = pd.DataFrame(weather_data)
    forecast_df['Month'] = forecast_df['Date'].dt.month
    forecast_df['Day'] = forecast_df['Date'].dt.day
    forecast_df['DayOfYear'] = forecast_df['Date'].dt.dayofyear
    forecast_df['Weekday'] = forecast_df['Date'].dt.weekday

    forecast_df = compute_derived_features(forecast_df)

    categorical_cols = ['AQI_Category', 'Primary_Pollutant', 'Secondary_Pollutant']
    for col in categorical_cols:
        if col in forecast_df.columns:
            fallback_label = le.classes_[0]
            forecast_df[col] = safe_label_transform(forecast_df[col].astype(str), le, fallback_label)

    for feature in model_features:
        if feature not in forecast_df.columns:
            forecast_df[feature] = 0

    X_forecast = forecast_df[model_features]
    X_forecast = X_forecast.apply(pd.to_numeric, errors="coerce")
    X_forecast_scaled = scaler.transform(X_forecast)
    X_forecast_imputed = imputer.transform(X_forecast_scaled)

    predictions = model.predict(X_forecast_imputed)
    forecast_df['Predicted_Fog'] = le.inverse_transform(predictions)

    st.subheader("Fog Prediction Results")
    result_df = forecast_df[['Date', 'Predicted_Fog']]
    result_df['Date'] = result_df['Date'].dt.strftime('%Y-%m-%d')
    st.table(result_df)

    st.subheader("Digital Forecast Screen")
    fig = plot_digital_forecast_screen(result_df)
    st.pyplot(fig)

st.markdown("""
### Instructions
1. Select the forecast date range (e.g., 2025-09-29 to 2025-10-03).
2. Enter weather data for each day (use IMD forecasts or historical averages):
   - Safdarjung_Max_Temp: 20.0–25.0°C
   - Safdarjung_Min_Temp: 8.0–15.0°C
   - Safdarjung_RH_1730/2030: 80–100%
   - Safdarjung_rainfall: 0.0–5.0 mm
   - MSLP_Diff: -2.0 to 2.0 hPa
   - Safdarjung_DPT_00UTC/15UTC: 10.0–20.0°C
   - Safdarjung_DBT_00UTC/15UTC: 15.0–25.0°C
   - Safdarjung_DPD_00UTC/15UTC: 0.0–5.0°C
   - Safdarjung_Direction_00UTC/15UTC: 0–360 degrees
   - Safdarjung_Speed_00UTC/15UTC: 0.0–10.0 km/h
   - WD_Latitude: 28.0–40.0
   - WD_Longitude: 70.0–80.0
   - AQI: 50–200
   - AQI_Category: No fog, Shallow, Moderate, Dense, Very dense
   - Primary/Secondary_Pollutant: PM2.5, PM10, NO2, SO2, CO, O3
3. Click 'Predict Fog' to view results and visualization.
""")
