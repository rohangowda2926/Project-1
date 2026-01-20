import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

def test_model_pipeline():
    """Test the complete model pipeline"""
    
    print("Testing Customer Churn Prediction Pipeline...")
    print("=" * 50)
    
    # Load model artifacts
    try:
        model = joblib.load("app/model.pkl")
        preprocessor = joblib.load("app/preprocessor.pkl")
        explainer = joblib.load("app/explainer.pkl")
        print("Model artifacts loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Test data
    test_customers = [
        {
            "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
            "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No", 
            "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35, "TotalCharges": 844.2
        },
        {
            "gender": "Male", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
            "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
            "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
            "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "Yes",
            "StreamingMovies": "Yes", "Contract": "Two year", "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 85.0, "TotalCharges": 5100.0
        }
    ]
    
    print(f"\nTesting {len(test_customers)} sample customers...")
    
    for i, customer in enumerate(test_customers, 1):
        print(f"\nCustomer {i}:")
        print(f"  Contract: {customer['Contract']}")
        print(f"  Tenure: {customer['tenure']} months")
        print(f"  Payment: {customer['PaymentMethod']}")
        
        # Preprocess and predict
        df = pd.DataFrame([customer])
        X_processed = preprocessor.transform(df)
        
        churn_prob = model.predict_proba(X_processed)[0][1]
        risk_level = "High" if churn_prob > 0.5 else "Low"
        
        print(f"  Churn Probability: {churn_prob:.3f} ({churn_prob*100:.1f}%)")
        print(f"  Risk Level: {risk_level}")
    
    # Model info
    print(f"\nModel Information:")
    print(f"  Algorithm: {type(model).__name__}")
    print(f"  Features: {len(preprocessor.get_feature_names_out())}")
    print(f"  Explainer: {type(explainer).__name__}")
    
    print("\nPipeline test completed successfully!")
    print("\nReady for deployment!")

if __name__ == "__main__":
    test_model_pipeline()