"""A synthetic smoke test for split, training, artifacts and held-out metrics."""

import json

import pandas as pd
import pytest

from ml import train


def test_missing_dataset_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError):
        train.load_data(tmp_path / "missing.csv")


def test_train_writes_held_out_metrics(tmp_path, monkeypatch):
    rows = []
    for i in range(90):
        churn = i % 3 == 0
        row = {
            "gender": "Female" if i % 2 else "Male",
            "SeniorCitizen": i % 2, "Partner": "No" if churn else "Yes",
            "Dependents": "No", "tenure": 4 + (i % 60),
            "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": "Fiber optic" if churn else "DSL",
            "OnlineSecurity": "No" if churn else "Yes",
            "OnlineBackup": "No", "DeviceProtection": "No",
            "TechSupport": "No", "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month" if churn else "Two year",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check" if churn else "Mailed check",
            "MonthlyCharges": float(35 + i % 40),
            "TotalCharges": float((35 + i % 40) * (4 + i % 60)),
            "Churn": "Yes" if churn else "No",
        }
        rows.append(row)
    path = tmp_path / "telco.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train, "ARTIFACTS", tmp_path / "app")
    metrics = train.train_models(path)
    assert metrics["test_rows"] == 18
    assert 0 <= metrics["test_roc_auc"] <= 1
    assert (tmp_path / "app" / "model.pkl").exists()
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
