"""Train and evaluate a churn classifier using an untouched test split."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ARTIFACTS = ROOT / "app"
FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [feature for feature in FEATURES if feature not in NUMERIC]


def load_data(path=DATA):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset missing: {path}. See README setup.")
    df = pd.read_csv(path)
    missing = set(FEATURES + ["Churn"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=FEATURES + ["Churn"]).copy()
    if not set(df["Churn"].unique()).issubset({"Yes", "No"}):
        raise ValueError("Churn must contain only Yes/No labels")
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def create_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def train_models(path=DATA):
    df = load_data(path)
    x, y = df[FEATURES], df["Churn"]
    x_dev, x_test, y_dev, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
    )
    prep = create_preprocessor()
    train_matrix = prep.fit_transform(x_train)
    val_matrix = prep.transform(x_val)
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    validation = {}
    for name, model in candidates.items():
        model.fit(train_matrix, y_train)
        validation[name] = roc_auc_score(y_val, model.predict_proba(val_matrix)[:, 1])
    selected = max(validation, key=validation.get)

    # Refit on development data; the test set has not influenced model choice.
    prep = create_preprocessor()
    dev_matrix = prep.fit_transform(x_dev)
    test_matrix = prep.transform(x_test)
    model = candidates[selected].__class__(**candidates[selected].get_params())
    model.fit(dev_matrix, y_dev)
    probabilities = model.predict_proba(test_matrix)[:, 1]
    metrics = {
        "selected_model": selected,
        "selection_metric": "validation ROC-AUC",
        "validation_roc_auc": {name: round(score, 4) for name, score in validation.items()},
        "test_roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "test_accuracy_at_0_5": round(float(accuracy_score(y_test, probabilities >= 0.5)), 4),
        "train_dev_rows": len(x_dev),
        "test_rows": len(x_test),
        "random_state": 42,
        "dataset": Path(path).name,
    }
    explainer = (shap.TreeExplainer(model) if selected == "RandomForest"
                 else shap.LinearExplainer(model, dev_matrix))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS / "model.pkl")
    joblib.dump(prep, ARTIFACTS / "preprocessor.pkl")
    joblib.dump(explainer, ARTIFACTS / "explainer.pkl")
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA, help="Path to Telco customer CSV")
    train_models(parser.parse_args().data)
