"""Run a local example after training model artifacts."""

import json

from app.main import predict_churn
from app.schemas import CustomerInput

SAMPLE = {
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

if __name__ == "__main__":
    result = predict_churn(CustomerInput(**SAMPLE))
    print(json.dumps(result.model_dump(), indent=2))
