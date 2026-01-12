import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import shap

def load_data():
    """Load and clean the Telco dataset"""
    # Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    
    # Clean TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()
    
    # Convert target
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    
    return df

def create_preprocessor():
    """Create preprocessing pipeline"""
    categorical_features = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod'
    ]
    
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numerical_features),
        ('cat', 'passthrough', categorical_features)
    ])
    
    return preprocessor

def train_model():
    """Train the churn prediction model"""
    # Load data
    df = load_data()
    
    # Features and target
    feature_cols = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
        'MonthlyCharges', 'TotalCharges'
    ]
    
    X = df[feature_cols]
    y = df['Churn']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create and fit preprocessor
    preprocessor = create_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_processed, y_train)
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    
    # Save artifacts
    joblib.dump(model, "../app/model.pkl")
    joblib.dump(preprocessor, "../app/preprocessor.pkl")
    joblib.dump(explainer, "../app/explainer.pkl")
    
    # Evaluate
    train_score = model.score(X_train_processed, y_train)
    test_score = model.score(X_test_processed, y_test)
    
    print(f"Training Accuracy: {train_score:.3f}")
    print(f"Test Accuracy: {test_score:.3f}")
    print("Model saved successfully!")

if __name__ == "__main__":
    train_model()