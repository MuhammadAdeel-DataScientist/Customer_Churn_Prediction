"""
Enhanced Streamlit App for Customer Churn Prediction
----------------------------------------------------
Better UI/UX with tabs, color themes, and HCI principles.
"""

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import MinMaxScaler

# ===============================
# Page Config
# ===============================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===============================
# Load Model
# ===============================
MODEL_PATH = os.path.join("models", "best_model.pkl")

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found. Please train your model first.")
    st.stop()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ===============================
# Custom Styling
# ===============================
st.markdown("""
    <style>
    .main {
        background-color: #f7f9fc;
        color: #111;
    }
    .stButton>button {
        background-color: #0066cc;
        color: white;
        border-radius: 8px;
        font-weight: bold;
        padding: 0.6em 1.2em;
    }
    .stButton>button:hover {
        background-color: #0052a3;
    }
    </style>
""", unsafe_allow_html=True)

# ===============================
# Tabs
# ===============================
tab1, tab2, tab3 = st.tabs(["🔍 Prediction", "📘 About", "📊 Dataset Info"])

# ===============================
# Tab 1 — Prediction
# ===============================
with tab1:
    st.title("📞 Customer Churn Prediction Dashboard")
    st.write("Enter customer details below to predict whether they are likely to churn or stay.")

    # Layout
    with st.container():
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            SeniorCitizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            Partner = st.selectbox("Partner", ["No", "Yes"])
            Dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)

        with col2:
            InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            PhoneService = st.selectbox("Phone Service", ["No", "Yes"])
            MultipleLines = st.selectbox("Multiple Lines", ["No", "Yes"])
            OnlineSecurity = st.selectbox("Online Security", ["No", "Yes"])
            OnlineBackup = st.selectbox("Online Backup", ["No", "Yes"])
            DeviceProtection = st.selectbox("Device Protection", ["No", "Yes"])

        with col3:
            TechSupport = st.selectbox("Tech Support", ["No", "Yes"])
            StreamingTV = st.selectbox("Streaming TV", ["No", "Yes"])
            StreamingMovies = st.selectbox("Streaming Movies", ["No", "Yes"])
            Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            PaperlessBilling = st.selectbox("Paperless Billing", ["No", "Yes"])
            PaymentMethod = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
            )
            MonthlyCharges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
            TotalCharges = st.number_input("Total Charges ($)", 0.0, 9000.0, 2500.0)

    # ===============================
    # Preprocessing Function
    # ===============================
    def preprocess_input(data_dict):
        df = pd.DataFrame([data_dict])
        binary_map = {"Yes": 1, "No": 0}
        for col in [
            'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'OnlineSecurity',
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
            'StreamingMovies', 'PaperlessBilling', 'SeniorCitizen'
        ]:
            df[col] = df[col].map(binary_map)

        df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
        df['InternetService'] = df['InternetService'].map({'DSL': 0, 'Fiber optic': 1, 'No': 2})
        df['Contract'] = df['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})
        df['PaymentMethod'] = df['PaymentMethod'].map({
            'Electronic check': 0,
            'Mailed check': 1,
            'Bank transfer (automatic)': 2,
            'Credit card (automatic)': 3
        })

        scaler = MinMaxScaler()
        scaler.fit([[0, 0, 0], [72, 200, 9000]])
        df[["tenure", "MonthlyCharges", "TotalCharges"]] = scaler.transform(
            df[["tenure", "MonthlyCharges", "TotalCharges"]]
        )
        return df

    # ===============================
    # Prediction Button
    # ===============================
    st.markdown("---")
    if st.button("🚀 Predict Churn"):
        with st.spinner("Analyzing customer data..."):
            input_data = {
                "gender": gender,
                "SeniorCitizen": SeniorCitizen,
                "Partner": Partner,
                "Dependents": Dependents,
                "tenure": tenure,
                "PhoneService": PhoneService,
                "MultipleLines": MultipleLines,
                "InternetService": InternetService,
                "OnlineSecurity": OnlineSecurity,
                "OnlineBackup": OnlineBackup,
                "DeviceProtection": DeviceProtection,
                "TechSupport": TechSupport,
                "StreamingTV": StreamingTV,
                "StreamingMovies": StreamingMovies,
                "Contract": Contract,
                "PaperlessBilling": PaperlessBilling,
                "PaymentMethod": PaymentMethod,
                "MonthlyCharges": MonthlyCharges,
                "TotalCharges": TotalCharges
            }

            df_input = preprocess_input(input_data)
            pred = model.predict(df_input)[0]
            prob = model.predict_proba(df_input)[0][1]

        st.markdown("### 🧾 Prediction Result")
        if pred == 1:
            st.error(f"⚠️ Customer is **likely to CHURN** (Probability: {prob:.2f})")
        else:
            st.success(f"✅ Customer is **likely to STAY** (Probability: {prob:.2f})")

# ===============================
# Tab 2 — About
# ===============================
with tab2:
    st.header("📘 About This Project")
    st.markdown("""
    This **Customer Churn Prediction System** helps telecom companies identify customers
    who are likely to discontinue their services.

    **Features**
    - Built using Python, Scikit-learn, and FastAPI
    - Interactive UI using Streamlit
    - Real-time churn probability predictions
    - SMOTE balancing to handle class imbalance

    **Developed by:** Muhammad Adeel  
    **Dataset:** Telco Customer Churn (Kaggle)
    """)

# ===============================
# Tab 3 — Dataset Info
# ===============================
with tab3:
    st.header("📊 Dataset Overview")
    st.markdown("""
    - **Total Samples:** ~7043  
    - **Features:** 21 (numeric, binary, categorical)  
    - **Target:** `Churn` (Yes/No)  
    - **Imbalanced:** Handled via SMOTE  
    """)
    st.image("results/confusion_matrix.png", caption="Model Performance Matrix", use_container_width=True)
    st.markdown("---")
    st.caption("High interpretability with precision: ~0.81 and recall: ~0.86.")