import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

def generate_shap_analysis():
    """Generate SHAP explanations and visualizations"""
    # Load model artifacts
    model = joblib.load("../app/model.pkl")
    preprocessor = joblib.load("../app/preprocessor.pkl")
    explainer = joblib.load("../app/explainer.pkl")
    
    # Load sample data
    df = pd.read_csv("../WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()
    
    feature_cols = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
        'MonthlyCharges', 'TotalCharges'
    ]
    
    X_sample = df[feature_cols].sample(100, random_state=42)
    X_processed = preprocessor.transform(X_sample)
    
    # Generate SHAP values
    shap_values = explainer.shap_values(X_processed)
    
    # Summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values[1], X_processed, 
                     feature_names=preprocessor.get_feature_names_out(),
                     show=False)
    plt.tight_layout()
    plt.savefig('../docs/shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Feature importance
    feature_importance = np.abs(shap_values[1]).mean(0)
    feature_names = preprocessor.get_feature_names_out()
    
    # Top 10 features
    top_indices = np.argsort(feature_importance)[-10:]
    
    plt.figure(figsize=(8, 6))
    plt.barh(range(len(top_indices)), feature_importance[top_indices])
    plt.yticks(range(len(top_indices)), [feature_names[i] for i in top_indices])
    plt.xlabel('Mean |SHAP Value|')
    plt.title('Top 10 Most Important Features')
    plt.tight_layout()
    plt.savefig('../docs/feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("SHAP analysis complete! Check docs/ for visualizations.")
    print("\nTop 5 Churn Drivers:")
    for i, idx in enumerate(top_indices[-5:][::-1]):
        print(f"{i+1}. {feature_names[idx]}: {feature_importance[idx]:.3f}")

if __name__ == "__main__":
    generate_shap_analysis()