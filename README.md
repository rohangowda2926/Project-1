# Telecom Customer Churn: Explainable ML Prototype

A reproducible baseline for predicting churn from customer account attributes.
The code compares logistic regression and random forest on a validation split,
then reports performance once on an untouched test split. A FastAPI endpoint and
local Streamlit UI use the selected model. SHAP shows model contributions for a
prediction; these are associations in the model, not causal reasons to contact a
customer.

This repository does **not** contain the source CSV or trained model files.
It has no verified performance result on the real dataset committed yet. Run
the experiment and inspect `metrics.json` before citing any score in a CV.

## Data and setup

The expected schema is the public IBM Telco Customer Churn sample, available
from [IBM's repository](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).
Download the CSV and pass its location explicitly. Do not commit the dataset or
trained pickle files. Use Python 3.11.

```sh
git clone https://github.com/rohangowda2926/Project-1.git
cd Project-1
python -m venv .venv
# Activate .venv, then:
pip install -r app/requirements.txt
python -m ml.train --data path/to/Telco-Customer-Churn.csv
python -m ml.evaluate
python -m demo
```

Training writes `metrics.json` and three local artifacts under `app/`.
The split is 60% training, 20% validation and 20% held-out test, stratified
with random state 42. Preprocessing is fitted on training data for model
selection, then fitted again on the development data before the final test.
Selection uses validation ROC-AUC; `metrics.json` records validation scores,
test ROC-AUC, test accuracy at threshold 0.5, sample counts and model choice.
It is a single split, so performance uncertainty and subgroup behavior still
need further study.

## Run the API or UI

From the repository root, after training:

```sh
uvicorn app.main:app --reload
# In another terminal:
streamlit run app/streamlit_app.py
```

API docs: http://127.0.0.1:8000/docs. The local UI normally opens at
http://localhost:8501. `GET /health` reports whether model artifacts loaded.
`POST /predict` accepts a JSON customer record with snake_case fields
matching `app/schemas.py`; a missing model returns 503 and invalid input 422.

Example request:

```json
{
  "gender": "Female",
  "senior_citizen": 0,
  "partner": "Yes",
  "dependents": "No",
  "tenure": 12,
  "phone_service": "Yes",
  "multiple_lines": "No",
  "internet_service": "Fiber optic",
  "online_security": "No",
  "online_backup": "Yes",
  "device_protection": "No",
  "tech_support": "No",
  "streaming_tv": "No",
  "streaming_movies": "No",
  "contract": "Month-to-month",
  "paperless_billing": "Yes",
  "payment_method": "Electronic check",
  "monthly_charges": 70.35,
  "total_charges": 844.2
}
```

The response contains a churn probability, a risk label at the 0.5 threshold,
and three largest absolute SHAP feature contributions for the positive class.
Feature names represent transformed numeric or categorical variables.
Probabilities have not been calibrated for operational use. The project does
not estimate the effect of a retention offer, prove causality, or demonstrate
a measured business impact.

## Verification

```sh
pip install pytest httpx==0.27.2
python -m pytest -q
```

CI runs API contract checks and a synthetic training smoke test. Synthetic
test metrics are only a software check and must not be reported as model
performance on the IBM data.

## Project files

- `ml/train.py`: split, model selection, held-out evaluation and artifacts.
- `ml/evaluate.py`: reads the held-out metrics recorded during training.
- `app/main.py`, `app/schemas.py`: inference API and input validation.
- `app/streamlit_app.py`: local input form and model explanation.
- `test_api.py`, `test_pipeline.py`: behavior checks.
- `demo.py`: local example inference.

No license file is present; reuse rights have not been granted.
