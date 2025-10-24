"""
api/main.py
-----------
FastAPI service for telecom churn prediction.
Loads the trained model (best_model.pkl) and exposes endpoints for health check and prediction.
"""

import os
import pickle
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware  # ADD THIS
from pydantic import BaseModel

# Initialize FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a telecom customer will churn based on input features.",
    version="1.0.0"
)

# ADD CORS MIDDLEWARE
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (for development)
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)

# Load trained model
MODEL_PATH = os.path.join("models", "best_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}. Please run training first!")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print("✅ Model loaded successfully for API inference.")


# Define input schema for prediction
class CustomerData(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: float
    PhoneService: int
    MultipleLines: int
    InternetService: int
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    StreamingTV: int
    StreamingMovies: int
    Contract: int
    PaperlessBilling: int
    PaymentMethod: int
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def root():
    """Health check route."""
    return {"message": "✅ Customer Churn Prediction API is running."}


@app.post("/predict")
def predict_churn(data: CustomerData):
    """Predict churn (1 = churn, 0 = no churn)."""
    df = pd.DataFrame([data.dict()])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1] if hasattr(model, "predict_proba") else None
    
    return {
        "prediction": int(prediction),
        "probability": round(float(probability), 4) if probability else "N/A",
        "result": "Churn" if prediction == 1 else "No Churn"
    }


# For local run: uvicorn api.main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)