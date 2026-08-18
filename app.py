import streamlit as st
import pandas as pd
import joblib


# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="centered"
)


# ==============================
# Load Model
# ==============================

model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")


# ==============================
# Title
# ==============================

st.title("💳 Fraud Detection System")

st.write(
    "Enter transaction details to check whether "
    "the transaction is normal or fraudulent."
)


# ==============================
# Input Fields
# ==============================

v1 = st.number_input("V1", value=0.0)

v2 = st.number_input("V2", value=0.0)

v3 = st.number_input("V3", value=0.0)

v4 = st.number_input("V4", value=0.0)

amount = st.number_input(
    "Amount",
    min_value=0.0,
    value=100.0
)


# ==============================
# Prediction Button
# ==============================

if st.button("🔍 Check Transaction"):

    # Scale Amount
    scaled_amount = scaler.transform(
        [[amount]]
    )[0][0]


    # Create input data
    input_data = pd.DataFrame(
        [[
            0,          # Time
            v1,
            v2,
            v3,
            v4,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            scaled_amount
        ]],
        columns=[
            "Time",
            "V1", "V2", "V3", "V4",
            "V5", "V6", "V7", "V8", "V9",
            "V10", "V11", "V12", "V13", "V14",
            "V15", "V16", "V17", "V18", "V19",
            "V20", "V21", "V22", "V23", "V24",
            "V25", "V26", "V27", "V28",
            "Amount"
        ]
    )


    # ==============================
    # Prediction
    # ==============================

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]


    fraud_probability = probability[1] * 100

    normal_probability = probability[0] * 100


    # ==============================
    # Result
    # ==============================

    if prediction == 1:

        st.error("🚨 Fraudulent Transaction")

        st.write(
            f"Fraud Probability: **{fraud_probability:.2f}%**"
        )

    else:

        st.success("✅ Normal Transaction")

        st.write(
            f"Normal Probability: **{normal_probability:.2f}%**"
        )


    # ==============================
    # Probability Chart
    # ==============================

    chart_data = pd.DataFrame(
        {
            "Class": ["Normal", "Fraud"],
            "Probability": [
                normal_probability,
                fraud_probability
            ]
        }
    )

    st.bar_chart(
        chart_data.set_index("Class")
    )