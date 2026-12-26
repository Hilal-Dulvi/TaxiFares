from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import train


MODEL_PATH = Path(__file__).with_name("model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Dubai Taxi Fare Estimator")
st.title("Dubai Taxi Fare Estimator")
st.write("Estimate a taxi fare in AED from trip details.")

with st.form("fare_estimate"):
    pickup_area = st.selectbox(
        "Pickup area",
        [
            "Dubai Airport",
            "Dubai Marina",
            "Downtown Dubai",
            "Deira",
            "Business Bay",
            "Al Barsha",
            "Jumeirah Village Circle",
            "Unknown",
        ],
    )
    time_of_day = st.selectbox(
        "Time of day",
        ["Daytime", "Morning peak", "Evening peak", "Night", "Unknown"],
    )
    booking_method = st.selectbox("Booking method", ["App", "Street", "Unknown"])
    distance_km = st.number_input(
        "Distance (km)", min_value=0.0, value=5.0, step=0.5
    )
    trip_duration_min = st.number_input(
        "Trip duration (minutes)", min_value=0.1, value=15.0, step=1.0
    )
    waiting_known = st.checkbox("Waiting time is known", value=True)
    waiting_time_min = st.number_input(
        "Waiting time (minutes)",
        min_value=0.0,
        value=0.0,
        step=1.0,
        disabled=not waiting_known,
    )
    toll_gates = st.number_input("Toll gates", min_value=0, value=0, step=1)
    passengers = st.number_input("Passengers", min_value=1, value=1, step=1)
    submitted = st.form_submit_button("Estimate fare")

if submitted:
    trip = pd.DataFrame(
        [
            {
                "pickup_area": pickup_area,
                "time_of_day": time_of_day,
                "booking_method": booking_method,
                "distance_km": distance_km,
                "trip_duration_min": trip_duration_min,
                "waiting_time_min": waiting_time_min if waiting_known else None,
                "toll_gates": toll_gates,
                "passengers": passengers,
            }
        ]
    )
    prediction = float(load_model().predict(trip)[0])
    st.metric("Estimated fare", f"AED {prediction:,.2f}")
