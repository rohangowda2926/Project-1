# 🎯 Explainable Customer Churn Prediction API

A production-ready machine learning system that predicts customer churn with explainable AI insights using FastAPI, scikit-learn, and SHAP.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd app
pip install -r requirements.txt
```

### 2. Train the Model
```bash
cd ml
# Download Telco dataset from Kaggle first
python train.py
```

### 3. Run the API
```bash
cd app
uvicorn main:app --reload
```

### 4. Test the API
Visit `http://localhost:8000/docs` for interactive Swagger UI

## 📊 API Endpoints

### Health Check
```
GET /health
```

### Predict Churn
```
POST /predict
```

**Example Request:**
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

**Example Response:**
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

## 🧠 Model Details

- **Algorithm**: Random Forest Classifier
- **Features**: 19 customer attributes
- **Preprocessing**: StandardScaler + One-hot encoding
- **Explainability**: SHAP TreeExplainer

## 📁 Project Structure

```
customer-churn-ml/
├── app/
│   ├── main.py              # FastAPI application
│   ├── schemas.py           # Pydantic models
│   ├── requirements.txt     # Dependencies
│   ├── model.pkl           # Trained model
│   ├── preprocessor.pkl    # Data preprocessor
│   └── explainer.pkl       # SHAP explainer
├── ml/
│   ├── train.py            # Model training
│   ├── evaluate.py         # Model evaluation
│   └── shap_analysis.py    # Explainability analysis
├── docs/
│   ├── shap_summary.png    # SHAP visualizations
│   └── feature_importance.png
└── README.md
```

## 🎯 Key Features

✅ **Production-Ready API** with FastAPI  
✅ **Input Validation** with Pydantic  
✅ **Explainable AI** with SHAP  
✅ **Risk Classification** (Low/High)  
✅ **Feature Importance** analysis  
✅ **Comprehensive Evaluation** metrics  

## 🔧 Development Workflow

1. **Train Model**: `python ml/train.py`
2. **Evaluate**: `python ml/evaluate.py`  
3. **Generate Insights**: `python ml/shap_analysis.py`
4. **Run API**: `uvicorn app.main:app --reload`

## 📈 Business Impact

This system helps businesses:
- **Identify** at-risk customers early
- **Understand** key churn drivers  
- **Take action** with targeted retention strategies
- **Reduce** customer acquisition costs

## 💼 Project Overview

This project demonstrates my ability to build end-to-end machine learning solutions that solve real business problems. I focused on creating a system that not only predicts customer churn accurately but also explains the reasoning behind each prediction - a critical requirement for business stakeholders who need to understand and act on model outputs.

**Key Technical Decisions:**
- Chose Random Forest for interpretability and performance balance
- Implemented SHAP for model explainability to meet business requirements
- Built RESTful API architecture for easy integration
- Used Pydantic for robust input validation and error handling
- Structured code for production deployment and maintenance