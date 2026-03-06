import os

import joblib
import numpy as np
import streamlit as st

model_path = os.path.join("models", "cricket_win_predictor_model.pkl")
model = joblib.load(model_path)

st.title("Cricket Win Predictor")

runs_left = st.number_input("Runs Left", min_value=0, max_value=250, step=1)
balls_left = st.number_input("Balls Left", min_value=0, max_value=120, step=1)
wickets_left = st.number_input("Wickets Left", min_value=0, max_value=10, step=1)
crr = st.number_input("Current Run Rate", min_value=0.0, max_value=20.0, step=0.1)
rrr = st.number_input("Required Run Rate", min_value=0.0, max_value=20.0, step=0.1)

if st.button("Predict"):

    run_rate_diff = rrr - crr

    if balls_left == 0:
        pressure_index = 0
    else:
        pressure_index = runs_left / balls_left

    features = np.array(
        [[runs_left, balls_left, wickets_left, crr, rrr, run_rate_diff, pressure_index]]
    )

    prediction = model.predict(features)

    st.success(f"Predicted Score: {prediction[0]:.2f}")
