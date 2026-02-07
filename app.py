import streamlit as st
import numpy as np
import joblib
import os

st.title("House Price Predictor")

# Load model
MODEL_PATH = os.path.join("models", "house_price_model.pkl")
model = joblib.load(MODEL_PATH)

MedInc = st.slider("Median Income", 0.5, 15.0, 5.0)
HouseAge = st.slider("House Age", 1, 50, 20)
AveRooms = st.slider("Average Rooms", 1.0, 10.0, 5.0)
AveBedrms = st.slider("Average Bedrooms", 0.5, 5.0, 1.0)
Population = st.slider("Population", 100, 5000, 1000)
AveOccup = st.slider("Average Occupancy", 1.0, 5.0, 3.0)
Latitude = st.slider("Latitude", 32.0, 42.0, 34.0)
Longitude = st.slider("Longitude", -124.0, -114.0, -118.0)

features = np.array([[
    MedInc, HouseAge, AveRooms, AveBedrms,
    Population, AveOccup, Latitude, Longitude
]])

if st.button("Predict"):
    price = model.predict(features)
    st.success(f"Estimated Price: ${price[0] * 100000:,.2f}")
