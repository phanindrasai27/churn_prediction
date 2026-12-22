import os
import pickle

import pandas as pd
import streamlit as st

MODEL_PATH = os.environ.get("CHURN_MODEL", "random_forest_model.pkl")
FEATURES = ["Age", "Subscription_Length_Months", "Monthly_Bill", "Total_Usage_GB",
            "Gender", "Location"]


def load_model(path=MODEL_PATH):
    """Load the trained pipeline written by train.py."""
    with open(path, "rb") as handle:
        return pickle.load(handle)


def predict_churn(model, input_data):
    """Predict churn for a frame with the raw feature columns."""
    return model.predict(input_data[FEATURES])


st.title("Customer Churn Prediction")

try:
    model = load_model()
except FileNotFoundError:
    st.error("random_forest_model.pkl is missing. Run `python train.py` in this "
             "folder first; it trains the model from the dataset and writes the file.")
    st.stop()

age = st.number_input("Age", min_value=0, max_value=100, step=1)
subscription_length = st.number_input("Subscription Length (Months)", min_value=0, max_value=100, step=1)
monthly_bill = st.number_input("Monthly Bill", min_value=0.0, step=1.0)
total_usage_gb = st.number_input("Total Usage (GB)", min_value=0, step=1)
gender = st.selectbox("Gender", ["Male", "Female"])
# The six locations are the ones the dataset contains, so the model has seen each.
location = st.selectbox("Location", ["Houston", "Los Angeles", "Miami", "New York", "Chicago", "San Francisco"])

if st.button("Predict"):
    input_df = pd.DataFrame({
        "Age": [age],
        "Subscription_Length_Months": [subscription_length],
        "Monthly_Bill": [monthly_bill],
        "Total_Usage_GB": [total_usage_gb],
        "Gender": [gender],
        "Location": [location],
    })
    predictions = predict_churn(model, input_df)
    if predictions[0] == 0:
        st.write("Prediction: Not Churned")
    else:
        st.write("Prediction: Churned")
