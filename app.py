
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os

st.set_page_config(
    page_title="Fraud Detection",
    page_icon="🔍",
    layout="centered"
)

st.title("Credit Card Fraud Detection")
st.markdown(
    "Enter transaction details below to check if it's fraudulent."
)

# Model loading
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "model.pkl"
)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("model.pkl file not found!")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    if model is None:
        raise ValueError("Loaded model is None!")

    return model


# Load model safely
model = None

try:
    model = load_model()
    st.success("Machine Learning Model Loaded Successfully!")

except Exception as e:
    st.error(f"Model Loading Error: {e}")
    st.warning(
        "Please check model.pkl and Scikit-learn version compatibility."
    )


st.subheader("Transaction Input")

col1, col2 = st.columns(2)

with col1:
    scaled_time = st.number_input(
        "Scaled Time",
        value=0.0,
        format="%.4f"
    )

    scaled_amount = st.number_input(
        "Scaled Amount",
        value=0.0,
        format="%.4f"
    )

with col2:
    st.markdown("**PCA Features (V1 – V28)**")

# Input features
feature_names = [f"V{i}" for i in range(1, 29)]

v_values = []
cols = st.columns(5)

for i, name in enumerate(feature_names):
    col = cols[i % 5]

    v_values.append(
        col.number_input(
            name,
            value=0.0,
            format="%.4f",
            key=name
        )
    )


# Prediction
if st.button(
    "Predict",
    type="primary",
    disabled=(model is None)
):

    try:
        # Prepare transaction data
        features = [scaled_amount, scaled_time] + v_values

        input_df = pd.DataFrame(
            [features],
            columns=[
                "scaled_amount",
                "scaled_time"
            ] + feature_names
        )

        # Match training feature order
        input_df = input_df[
            feature_names + [
                "scaled_amount",
                "scaled_time"
            ]
        ]

        # Predict
        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(input_df)[0][1]

        st.divider()

        if prediction == 1:
            st.error(
                f"FRAUD DETECTED — Confidence: {probability * 100:.1f}%"
            )
        else:
            st.success(
                f"Legitimate Transaction — Fraud probability: {probability * 100:.1f}%"
            )

        st.progress(
            float(probability),
            text=f"Fraud Risk: {probability * 100:.1f}%"
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")


st.divider()

st.caption(
    "Built with Scikit-learn + Streamlit · "
    "Trained on Kaggle Credit Card Fraud Dataset"
)
