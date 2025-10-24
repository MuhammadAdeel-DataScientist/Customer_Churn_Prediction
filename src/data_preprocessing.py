"""
data_preprocessing.py
---------------------
Handles loading, cleaning, encoding, scaling, and splitting of
the Telco Customer Churn dataset.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from imblearn.over_sampling import SMOTE


def load_data(file_path: str) -> pd.DataFrame:
    """Load dataset from CSV file."""
    df = pd.read_csv(file_path)
    print(f"✅ Data loaded successfully. Shape: {df.shape}")
    return df


def clean_and_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and prepare the dataset for modeling."""
    # Drop non-informative column
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # Convert TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors="coerce")
    
    # Handle missing values
    df = df.dropna()
    
    # Replace service-related values BEFORE binary encoding
    service_cols = [
        'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    
    for col in service_cols:
        if col in df.columns:
            df[col] = df[col].replace({
                'No phone service': 'No',
                'No internet service': 'No'
            })
    
    # Binary encoding using map() NOT replace()
    binary_cols = [
        'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies',
        'PaperlessBilling', 'Churn'
    ]
    
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"No": 0, "Yes": 1})
    
    # Label encode categorical columns
    categorical_cols = ['gender', 'InternetService', 'Contract', 'PaymentMethod']
    
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
    
    # Scale numeric columns
    scaler = MinMaxScaler()
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    
    print("🧹 Data cleaned and transformed successfully.")
    return df


def split_and_balance(df: pd.DataFrame, target_col: str = "Churn"):
    """Split data into train/test and balance using SMOTE."""
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"⚖️  After SMOTE: X={X_res.shape}, y={y_res.shape}")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.33, random_state=42
    )
    print("📊 Train/test split completed.")
    return X_train, X_test, y_train, y_test


def preprocess_pipeline(file_path: str):
    """Complete preprocessing pipeline."""
    df = load_data(file_path)
    df = clean_and_transform(df)
    X_train, X_test, y_train, y_test = split_and_balance(df)
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = preprocess_pipeline(
        r"D:\Customer_Churn_Prediction\data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )
    print("\n" + "="*50)
    print("✅ PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("="*50)
    print(f"📊 X_train shape: {X_train.shape}")
    print(f"📊 X_test shape:  {X_test.shape}")
    print(f"📊 y_train shape: {y_train.shape}")
    print(f"📊 y_test shape:  {y_test.shape}")
    print("="*50)