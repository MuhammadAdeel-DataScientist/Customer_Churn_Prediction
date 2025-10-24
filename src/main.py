"""
main.py
-------
Main runner script for the Customer Churn Prediction Project.
Executes the full pipeline:
1️⃣ Data Preprocessing
2️⃣ Model Training
3️⃣ Model Evaluation
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__))) 

import os
from src.data_preprocessing import preprocess_pipeline
from src.train_model import train_and_save_models
from src.evaluate_model import evaluate_model


def main():
    print("\n==================================================")
    print("🏁 STARTING CUSTOMER CHURN PREDICTION PIPELINE")
    print("==================================================")

    # Paths
    data_path = r"D:\Customer_Churn_Prediction\data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv"
    model_path = r"D:\Customer_Churn_Prediction\models\best_model.pkl"

    # Step 1️⃣ — Preprocessing
    print("\n[STEP 1️⃣] DATA PREPROCESSING\n")
    X_train, X_test, y_train, y_test = preprocess_pipeline(data_path)

    # Step 2️⃣ — Training
    print("\n[STEP 2️⃣] MODEL TRAINING\n")
    train_and_save_models(data_path)

    # Step 3️⃣ — Evaluation
    print("\n[STEP 3️⃣] MODEL EVALUATION\n")
    evaluate_model(model_path, data_path)

    print("\n==================================================")
    print("✅ FULL PIPELINE COMPLETED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    main()
