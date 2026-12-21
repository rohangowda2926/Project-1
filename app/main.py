"""Churn inference API. Train locally before starting the service."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import CustomerInput, PredictionResponse

ARTIFACTS = Path(__file__).resolve().parent
app = FastAPI(title="Customer Churn Prediction API", version="1.1.0")
COLUMNS = {
    "senior_citizen": "SeniorCitizen", "partner": "Partner",
    "dependents": "Dependents", "phone_service": "PhoneService",
    "multiple_lines": "MultipleLines", "internet_service": "InternetService",
    "online_security": "OnlineSecurity", "online_backup": "OnlineBackup",
    "device_protection": "DeviceProtection", "tech_support": "TechSupport",
    "streaming_tv": "StreamingTV", "streaming_movies": "StreamingMovies",
    "contract": "Contract", "paperless_billing": "PaperlessBilling",
    "payment_method": "PaymentMethod", "monthly_charges": "MonthlyCharges",
    "total_charges": "TotalCharges",
}


def load_artifacts():
    paths = [ARTIFACTS / name for name in ("model.pkl", "preprocessor.pkl", "explainer.pkl")]
    if not all(path.exists() for path in paths):
        return None, None, None
    # joblib/pickle artifacts must be created locally from trusted training code.
    return tuple(joblib.load(path) for path in paths)


model, preprocessor, explainer = load_artifacts()


@app.get("/health")
def health_check():
    return {"status": "healthy" if model is not None else "model_missing",
            "model_loaded": model is not None}


def positive_class_shap(values, feature_count):
    """Handle older list output and newer sample/feature/class arrays."""
    if isinstance(values, list):
        arr = np.asarray(values[1])
    else:
        arr = np.asarray(getattr(values, "values", values))
    if arr.ndim == 3:
        arr = arr[0, :, 1]
    elif arr.ndim == 2:
        arr = arr[0]
    if arr.ndim != 1 or len(arr) != feature_count:
        raise ValueError(f"Unexpected SHAP shape: {arr.shape}")
    return arr


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerInput):
    if model is None or preprocessor is None or explainer is None:
        raise HTTPException(status_code=503, detail="Train the model first")
    values = customer.model_dump()
    row = {COLUMNS.get(key, key): value for key, value in values.items()}
    matrix = preprocessor.transform(pd.DataFrame([row]))
    probability = float(model.predict_proba(matrix)[0, 1])
    names = preprocessor.get_feature_names_out()
    impacts = positive_class_shap(explainer.shap_values(matrix), len(names))
    indices = np.argsort(np.abs(impacts))[-3:][::-1]
    return PredictionResponse(
        churn_probability=round(probability, 3),
        risk_level="High" if probability >= 0.5 else "Low",
        top_factors=[{"feature": str(names[i]), "impact": float(impacts[i])}
                     for i in indices],
    )
