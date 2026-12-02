"""
STEP 5: Simple order interface.
Run:  streamlit run app.py   (after running train.py once)
"""
import joblib
import pandas as pd
import streamlit as st

model = joblib.load("best_model.pkl")
options = joblib.load("options.pkl")

st.title("🍔 Delivery Time Predictor")
st.write("Enter your order details to see the estimated delivery time.")

distance = st.slider("Distance (km)", 0.5, 25.0, 5.0, 0.5)
traffic = st.selectbox("Traffic level", options["traffic"])
weather = st.selectbox("Weather", options["weather"])
hour = st.slider("Order time (hour of day, 0-23)", 0, 23, 13)

if st.button("Place Order"):
    row = pd.DataFrame(
        [{"Distance_km": distance, "Traffic": traffic, "Weather": weather, "Order_hour": hour}]
    )
    minutes = model.predict(row)[0]
    st.success(f"Estimated delivery time: {minutes:.0f} minutes")
