import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model():
    """Evaluate the trained model"""
    # Load test data (you'd need to save this during training)
    model = joblib.load("../app/model.pkl")
    preprocessor = joblib.load("../app/preprocessor.pkl")
    
    # Load original data for evaluation
    df = pd.read_csv("../WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    
    feature_cols = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
        'MonthlyCharges', 'TotalCharges'
    ]
    
    X = df[feature_cols]
    y = df['Churn']
    
    # Process and predict
    X_processed = preprocessor.transform(X)
    y_pred = model.predict(X_processed)
    y_prob = model.predict_proba(X_processed)[:, 1]
    
    # Metrics
    print("=== Model Evaluation ===")
    print(f"ROC-AUC Score: {roc_auc_score(y, y_prob):.3f}")
    print("\nClassification Report:")
    print(classification_report(y, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('../docs/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Evaluation complete! Check docs/ for visualizations.")

if __name__ == "__main__":
    evaluate_model()