
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ML Prediction App",
    page_icon="📊",
    layout="centered"
)

st.title("Machine Learning Prediction App")
st.write("Enter the details below to generate a prediction.")

MODEL_PATH = Path(__file__).parent / "model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("model.pkl not found. Upload it alongside app.py.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.subheader("Enter Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 0, 120, 30)
    number_of_children = st.number_input(
        "Number of Children", 0, 30, 0
    )

with col2:
    chronic_conditions_count = st.number_input(
        "Chronic Conditions Count", 0, 50, 0
    )
    annual_medicine_spend = st.number_input(
        "Annual Medicine Spend", min_value=0.0, value=0.0
    )

if st.button("Predict", type="primary"):
    input_data = pd.DataFrame([{
        "age": age,
        "number_of_children": number_of_children,
        "chronic_conditions_count": chronic_conditions_count,
        "annual_medicine_spend": annual_medicine_spend
    }])

    try:
        prediction = model.predict(input_data)
        result = float(np.asarray(prediction).reshape(-1)[0])

        st.success("Prediction Successful!")
        st.metric("Predicted Value", f"{result:,.2f}")

    except Exception as e:
        st.error(f"Prediction error: {e}")
