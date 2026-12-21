# Customer Churn Prediction with Explainable AI

A prototype machine learning project for predicting telecom customer churn. The repository currently requires the Telco CSV and locally trained model artifacts to run.

## Problem Statement

Customer churn is a critical business challenge for telecom and subscription companies. This project builds an end-to-end ML system that:
- Predicts which customers are likely to churn
- Explains the key factors driving churn decisions
- Provides actionable insights for retention strategies

## Solution Architecture

```
Data → Preprocessing → ML Model → SHAP Explainer → FastAPI → Business Insights
```

## Tech Stack

- **Python** - Core programming language
- **scikit-learn** - Machine learning models (Random Forest, Logistic Regression)
- **SHAP** - Model explainability and feature importance
- **FastAPI** - REST API framework
- **Pydantic** - Data validation and serialization
- **Streamlit** - Interactive web application
- **Pandas/NumPy** - Data manipulation and analysis

## API Endpoints

### Health Check
```http
GET /health
```

### Predict Churn
```http
POST /predict
Content-Type: application/json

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

**Response:**
```json
{
  "churn_probability": 0.742,
  "risk_level": "High",
  "top_factors": [
    {"feature": "contract_Month-to-month", "impact": 0.234},
    {"feature": "payment_method_Electronic check", "impact": 0.187},
    {"feature": "monthly_charges", "impact": 0.156}
  ]
}
```

## Quick Start

### 1. Clone and Setup
```bash
git clone https://github.com/rohangowda2926/Project-1.git
cd Project-1
pip install -r app/requirements.txt
# Place WA_Fn-UseC_-Telco-Customer-Churn.csv at the repository root
```

### 2. Train the Model
```bash
python -m ml.train
```

### 3. Run the API
```bash
uvicorn app.main:app --reload
```

### 4. Access the Web App
```bash
streamlit run app/streamlit_app.py
```

Visit `http://localhost:8000/docs` for API documentation or `http://localhost:8501` for the web interface.

## Model Performance

- **Algorithm**: Random Forest Classifier
- **Metrics**: Run the training script on a held-out split and report the resulting metrics. No verified run artifact is committed here.
- **Features**: 19 customer attributes
- **Dataset**: Telco Customer Churn (download separately; CSV is not included)

## Key Features

✅ **Explainable AI** - SHAP values explain each prediction  
✅ **API prototype** - FastAPI request validation  
✅ **Interactive UI** - Streamlit web application  
✅ **Business Focused** - Actionable retention insights  

## Project Structure

```
customer-churn-ml/
├── app/
│   ├── main.py              # FastAPI application
│   ├── streamlit_app.py     # Web interface
│   ├── schemas.py           # Data validation models
│   ├── requirements.txt     # Dependencies
│   ├── model.pkl           # Trained ML model
│   ├── preprocessor.pkl    # Data preprocessing pipeline
│   └── explainer.pkl       # SHAP explainer
├── ml/
│   ├── train.py            # Model training pipeline
│   ├── evaluate.py         # Model evaluation metrics
│   └── shap_analysis.py    # Explainability analysis
├── docs/
│   ├── shap_summary.png    # Feature importance plots
│   └── confusion_matrix.png
├── demo.py                 # Standalone prediction demo
└── README.md
```

## Business Impact

This system enables businesses to:
- **Identify** at-risk customers before they churn
- **Understand** the key drivers of customer churn
- **Take action** with targeted retention campaigns
- **Reduce** customer acquisition costs by improving retention

## Deployment

The API is designed for cloud deployment on:
- **AWS EC2** with Docker containers
- **Render** for quick deployment
- **Heroku** for prototyping

## Development Workflow

1. **Data Analysis** → Explore customer patterns
2. **Feature Engineering** → Create predictive features  
3. **Model Training** → Train and validate models
4. **Explainability** → Generate SHAP insights
5. **API Development** → Build FastAPI endpoints
6. **Testing** → Validate predictions and performance
7. **Deployment** → Deploy to cloud platform

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

No license file is included yet; do not assume reuse rights.