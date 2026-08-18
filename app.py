import streamlit as st
import pandas as pd
import pickle
import joblib


# ==========================================
# LOAD MODEL AND SCALER
# ==========================================

try:
    try:
        model = joblib.load("fraud_model.pkl")
    except:
        with open("fraud_model.pkl", "rb") as f:
            model = pickle.load(f)

    try:
        scaler = joblib.load("scaler.pkl")
    except:
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)

except Exception as e:
    st.error("Could not load the model or scaler.")
    st.error(str(e))
    st.stop()


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="centered"
)


# ==========================================
# TITLE
# ==========================================

st.title("💳 Fraud Detection System")

st.write(
    "A Machine Learning system that predicts whether "
    "a credit card transaction is Normal or Fraudulent."
)

st.divider()


# ==========================================
# INPUT SECTION
# ==========================================

st.subheader("🔍 Transaction Details")

time_value = st.number_input(
    "Transaction Time",
    min_value=0.0,
    value=0.0
)

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=100.0
)


# ==========================================
# CHECK TRANSACTION
# ==========================================

if st.button("🔎 Check Transaction", type="primary"):

    try:
        # --------------------------------------
        # Scale Amount
        # --------------------------------------

        scaled_amount = scaler.transform(
            [[amount]]
        )[0][0]


        # --------------------------------------
        # Create 30 input features
        #
        # Time
        # V1 - V28
        # scaled Amount
        # --------------------------------------

        input_values = [
            time_value,

            # V1 - V10
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,

            # V11 - V20
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,

            # V21 - V28
            0, 0, 0, 0,
            0, 0, 0, 0,

            # Scaled Amount
            scaled_amount
        ]


        # --------------------------------------
        # Column names
        # --------------------------------------

        columns = [
            "Time",

            "V1", "V2", "V3", "V4", "V5",
            "V6", "V7", "V8", "V9", "V10",

            "V11", "V12", "V13", "V14", "V15",
            "V16", "V17", "V18", "V19", "V20",

            "V21", "V22", "V23", "V24",
            "V25", "V26", "V27", "V28",

            "Amount"
        ]


        # --------------------------------------
        # Create DataFrame
        # --------------------------------------

        input_data = pd.DataFrame(
            [input_values],
            columns=columns
        )


        # --------------------------------------
        # Prediction
        # --------------------------------------

        prediction = model.predict(input_data)[0]


        # --------------------------------------
        # Probability
        # --------------------------------------

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]

            normal_probability = probabilities[0] * 100
            fraud_probability = probabilities[1] * 100

        else:

            normal_probability = 0
            fraud_probability = 0


        # ======================================
        # DISPLAY RESULT
        # ======================================

        st.divider()

        st.subheader("📊 Prediction Result")


        if prediction == 1:

            st.error("🚨 FRAUDULENT TRANSACTION")

        else:

            st.success("✅ NORMAL TRANSACTION")


        # --------------------------------------
        # Probability display
        # --------------------------------------

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Normal Probability",
                f"{normal_probability:.2f}%"
            )

        with col2:
            st.metric(
                "Fraud Probability",
                f"{fraud_probability:.2f}%"
            )


        # --------------------------------------
        # Chart
        # --------------------------------------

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


    except Exception as e:

        st.error("❌ Prediction Error")

        st.code(str(e))