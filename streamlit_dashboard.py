import streamlit as st
import joblib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load model and features
# -----------------------------
model = joblib.load("fraud_model.pkl")

with open("features.json") as f:
    features = json.load(f)

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide"
)

st.title("AI Credit Card Fraud Detection Dashboard")

st.markdown(
"""
This dashboard predicts whether a **credit card transaction is fraudulent** using a trained Machine Learning model.
"""
)

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Transaction Features")

input_data = []

for feature in features:
    value = st.sidebar.number_input(feature, value=0.0)
    input_data.append(value)

input_array = np.array(input_data).reshape(1, -1)

# -----------------------------
# Prediction Section
# -----------------------------
col1, col2 = st.columns(2)

if st.sidebar.button("Predict Transaction"):

    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0][1]

    with col1:

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Fraudulent Transaction Detected")
        else:
            st.success(" Legitimate Transaction")

        st.metric(
            label="Fraud Probability",
            value=f"{probability:.4f}"
        )

    # -----------------------------
    # Probability Visualization
    # -----------------------------
    with col2:

        st.subheader("Fraud Probability Meter")

        fig, ax = plt.subplots()

        ax.bar(["Fraud Probability"], [probability])
        ax.set_ylim(0,1)

        st.pyplot(fig)

# -----------------------------
# Feature Importance Section
# -----------------------------

st.markdown("---")
st.header("Feature Importance")

try:

    importances = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    st.dataframe(importance_df)

    fig, ax = plt.subplots()

    ax.barh(
        importance_df["Feature"][:15],
        importance_df["Importance"][:15]
    )

    ax.set_title("Top 15 Important Features")

    st.pyplot(fig)

except:
    st.info("Feature importance not available for this model.")

# -----------------------------
# Example Dataset Viewer
# -----------------------------

st.markdown("---")
st.header(" Dataset Preview")

try:

    df = pd.read_csv("creditcard.csv")

    st.write("Dataset Shape:", df.shape)

    st.dataframe(df.head())

except:
    st.warning("Dataset not found.") 


st.markdown("---")
st.markdown("Created by **Nishat Tasnim**")