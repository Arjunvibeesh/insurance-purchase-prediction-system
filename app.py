import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("insurance_model.pkl")
scaler = joblib.load("scaler.pkl")

# Page settings
st.set_page_config(
    page_title="Insurance Purchase Prediction",
    page_icon="🏥",
    layout="centered"
)

# Title
st.title("Insurance Purchase Prediction System")

st.write(
    "Enter the customer's Age and Estimated Salary to predict whether they are likely to purchase insurance."
)

# User Inputs
age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)

salary = st.number_input(
    "Estimated Salary",
    min_value=0,
    max_value=100000000,
    value=50000,
    step=1000
)

# Prediction Button
if st.button("Predict"):

    input_data = np.array([[age, salary]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    probability = model.predict_proba(input_scaled)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.success("Customer is likely to purchase insurance")
        st.write(
            f"Confidence: {probability[0][1]*100:.2f}%"
        )

    else:
        st.error(" Customer is unlikely to purchase insurance")
        st.write(
            f"Confidence: {probability[0][0]*100:.2f}%"
        )

# Footer
st.markdown("---")
st.caption("Machine Learning Insurance Prediction Project")