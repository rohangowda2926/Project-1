"""API contract checks without requiring proprietary model artifacts."""

import numpy as np
from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)
CUSTOMER = {
    "gender": "Female", "senior_citizen": 0, "partner": "Yes",
    "dependents": "No", "tenure": 12, "phone_service": "Yes",
    "multiple_lines": "No", "internet_service": "Fiber optic",
    "online_security": "No", "online_backup": "Yes",
    "device_protection": "No", "tech_support": "No",
    "streaming_tv": "No", "streaming_movies": "No",
    "contract": "Month-to-month", "paperless_billing": "Yes",
    "payment_method": "Electronic check", "monthly_charges": 70.35,
    "total_charges": 844.2,
}


def test_missing_artifacts_return_503(monkeypatch):
    monkeypatch.setattr(main, "model", None)
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 503


def test_prediction_maps_api_fields_to_training_features(monkeypatch):
    class Preprocessor:
        def transform(self, frame):
            assert frame.loc[0, "SeniorCitizen"] == 0
            assert frame.loc[0, "MonthlyCharges"] == 70.35
            assert frame.loc[0, "Contract"] == "Month-to-month"
            assert "senior_citizen" not in frame.columns
            return np.array([[1.0, 0.0, 2.0]])

        def get_feature_names_out(self):
            return np.array(["num__tenure", "cat__Contract", "num__MonthlyCharges"])

    class Model:
        def predict_proba(self, matrix):
            return np.array([[0.3, 0.7]])

    class Explainer:
        def shap_values(self, matrix):
            return [np.array([[0.0, 0.0, 0.0]]),
                    np.array([[0.1, -0.3, 0.2]])]

    monkeypatch.setattr(main, "model", Model())
    monkeypatch.setattr(main, "preprocessor", Preprocessor())
    monkeypatch.setattr(main, "explainer", Explainer())
    result = client.post("/predict", json=CUSTOMER)
    assert result.status_code == 200
    payload = result.json()
    assert payload["churn_probability"] == 0.7
    assert payload["risk_level"] == "High"
    assert payload["top_factors"][0] == {"feature": "cat__Contract", "impact": -0.3}


def test_invalid_customer_is_rejected():
    invalid = {**CUSTOMER, "tenure": -1}
    assert client.post("/predict", json=invalid).status_code == 422
