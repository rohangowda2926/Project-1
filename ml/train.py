import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, classification_report
import joblib
import shap

def load_data():
    """Load and clean the Telco dataset"""
    df = pd.read_csv("../WA_Fn-UseC_-Telco-Customer-Churn.csv")
    
    # Clean TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()
    
    # Convert target
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    
    print(f"Dataset loaded: {len(df)} customers")
    print(f"Churn rate: {df['Churn'].mean():.1%}")
    
    return df

def create_preprocessor():
    """Create preprocessing pipeline"""
    categorical_features = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod'
    ]
    
    numerical_features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ])
    
    return preprocessor

def train_models():
    """Train multiple models and select the best one"""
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
    
    print("\nTraining models...")
    
    # Train Logistic Regression
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train_processed, y_train)
    lr_auc = roc_auc_score(y_test, lr_model.predict_proba(X_test_processed)[:, 1])
    
    # Train Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_processed, y_train)
    rf_auc = roc_auc_score(y_test, rf_model.predict_proba(X_test_processed)[:, 1])
    
    print(f"Logistic Regression ROC-AUC: {lr_auc:.3f}")
    print(f"Random Forest ROC-AUC: {rf_auc:.3f}")
    
    # Select best model
    if rf_auc > lr_auc:
        best_model = rf_model
        model_name = "Random Forest"
        best_auc = rf_auc
    else:
        best_model = lr_model
        model_name = "Logistic Regression"
        best_auc = lr_auc
    
    print(f"\nBest model: {model_name} (ROC-AUC: {best_auc:.3f})")
    
    # Create SHAP explainer
    if model_name == "Random Forest":
        explainer = shap.TreeExplainer(best_model)
    else:
        explainer = shap.LinearExplainer(best_model, X_train_processed)
    
    # Save artifacts
    joblib.dump(best_model, "../app/model.pkl")
    joblib.dump(preprocessor, "../app/preprocessor.pkl")
    joblib.dump(explainer, "../app/explainer.pkl")
    
    # Final evaluation
    train_score = best_model.score(X_train_processed, y_train)
    test_score = best_model.score(X_test_processed, y_test)
    
    print(f"\nFinal Results:")
    print(f"Training Accuracy: {train_score:.3f}")
    print(f"Test Accuracy: {test_score:.3f}")
    print(f"ROC-AUC Score: {best_auc:.3f}")
    print("\nModel artifacts saved successfully!")
    
    return best_model, preprocessor, explainer

if __name__ == "__main__":
    train_models()