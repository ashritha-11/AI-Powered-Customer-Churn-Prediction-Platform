
import streamlit as st
import numpy as np
import tensorflow as tf
import joblib

st.set_page_config(page_title="Customer Churn Predictor", layout="centered")

st.title("📊 AI Customer Churn Prediction Platform")

# Load trained model and artifacts
model = tf.keras.models.load_model("model/churn_model.h5")
scaler = joblib.load("model/scaler.pkl")
features = joblib.load("model/features.pkl")

st.subheader("Enter Customer Details")

inputs = []

for feature in features:
    val = st.number_input(feature, value=0.0)
    inputs.append(val)

if st.button("Predict Churn"):
    input_array = np.array(inputs).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)[0][0]

    if prediction > 0.5:
        st.error("⚠ Customer is LIKELY TO CHURN")
    else:
        st.success("✅ Customer will STAY")
