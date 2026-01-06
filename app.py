import streamlit as st
import joblib
import numpy as np
import os

# -------------------------
# App configuration
# -------------------------
st.set_page_config(page_title="Bike Sharing Demand Predictor", page_icon="🚲")
st.title("🚲 Bike Sharing Demand Prediction")
st.write("Predict the number of bikes rented based on weather and date features.")

# -------------------------
# Base directory (IMPORTANT)
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "bike_demand_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
SELECTOR_PATH = os.path.join(BASE_DIR, "models", "feature_selector.pkl")

# -------------------------
# Load models safely
# -------------------------
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    selector = joblib.load(SELECTOR_PATH)
except Exception as e:
    st.error(f"❌ Model files not found or failed to load: {e}")
    st.stop()

# -------------------------
# User Inputs
# -------------------------
season = st.selectbox("Season (1=Spring, 2=Summer, 3=Fall, 4=Winter)", [1, 2, 3, 4])
holiday = st.selectbox("Holiday", [0, 1])
workingday = st.selectbox("Working Day", [0, 1])
weathersit = st.selectbox("Weather Situation (1–4)", [1, 2, 3, 4])

temp = st.slider("Temperature (Normalized)", 0.0, 1.0, 0.5)
atemp = st.slider("Feels Like Temperature (Normalized)", 0.0, 1.0, 0.5)
hum = st.slider("Humidity (Normalized)", 0.0, 1.0, 0.5)
windspeed = st.slider("Windspeed (Normalized)", 0.0, 1.0, 0.5)

weekday = st.selectbox("Weekday (0=Monday)", [0, 1, 2, 3, 4, 5, 6])
month = st.selectbox("Month", list(range(1, 13)))

# -------------------------
# Prediction
# -------------------------
if st.button("Predict Bike Demand"):
    input_data = np.array([[
        season, holiday, workingday, weathersit,
        temp, atemp, hum, windspeed,
        weekday, month
    ]])

    input_scaled = scaler.transform(input_data)
    input_selected = selector.transform(input_scaled)
    prediction = model.predict(input_selected)

    st.success(f"🚴 Predicted Bike Demand: {int(prediction[0])}")
