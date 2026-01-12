from fastapi import FastAPI, HTTPException
from schemas import CustomerInput, PredictionResponse
import joblib
import pandas as pd
import numpy as np
import shap
from pathlib import Path

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

# Load model and preprocessor
try:
    model = joblib.load("model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    explainer = joblib.load("explainer.pkl")
except FileNotFoundError:
    model = None
    preprocessor = None
    explainer = None

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Convert input to DataFrame
    data = pd.DataFrame([customer.dict()])
    
    # Preprocess
    X_processed = preprocessor.transform(data)
    
    # Predict
    churn_prob = model.predict_proba(X_processed)[0][1]
    risk_level = "High" if churn_prob > 0.5 else "Low"
    
    # SHAP explanation
    shap_values = explainer.shap_values(X_processed)[0]
    feature_names = preprocessor.get_feature_names_out()
    
    # Top 3 factors
    top_indices = np.argsort(np.abs(shap_values))[-3:][::-1]
    top_factors = [
        {"feature": feature_names[i], "impact": float(shap_values[i])}
        for i in top_indices
    ]
    
    return PredictionResponse(
        churn_probability=round(churn_prob, 3),
        risk_level=risk_level,
        top_factors=top_factors
    )