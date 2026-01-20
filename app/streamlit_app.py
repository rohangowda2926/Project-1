import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Load model
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    explainer = joblib.load("explainer.pkl")
    return model, preprocessor, explainer

def main():
    st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")
    
    st.title("🎯 Customer Churn Prediction System")
    st.markdown("**Predict customer churn with explainable AI insights**")
    
    # Load model
    try:
        model, preprocessor, explainer = load_model()
        st.success("✅ Model loaded successfully!")
    except:
        st.error("❌ Model files not found. Please train the model first.")
        return
    
    # Sidebar for input
    st.sidebar.header("Customer Information")
    
    # Input fields
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1])
    partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
    dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
    tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
    
    phone_service = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.sidebar.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    
    online_security = st.sidebar.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup = st.sidebar.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device_protection = st.sidebar.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support = st.sidebar.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    
    streaming_tv = st.sidebar.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.sidebar.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    
    contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.sidebar.selectbox("Payment Method", 
                                        ["Electronic check", "Mailed check", 
                                         "Bank transfer (automatic)", "Credit card (automatic)"])
    
    monthly_charges = st.sidebar.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
    total_charges = st.sidebar.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0)
    
    # Predict button
    if st.sidebar.button("🔮 Predict Churn", type="primary"):
        
        # Create input data
        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }
        
        # Make prediction
        df = pd.DataFrame([customer_data])
        X_processed = preprocessor.transform(df)
        
        churn_prob = model.predict_proba(X_processed)[0][1]
        risk_level = "High" if churn_prob > 0.5 else "Low"
        
        # SHAP explanation
        shap_values = explainer.shap_values(X_processed)
        if len(shap_values) == 2:
            shap_values = shap_values[1][0]
        else:
            shap_values = shap_values[0]
        
        feature_names = preprocessor.get_feature_names_out()
        top_indices = np.argsort(np.abs(shap_values))[-5:][::-1]
        
        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Prediction Results")
            
            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = churn_prob * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Churn Probability (%)"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "red" if churn_prob > 0.5 else "green"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgreen"},
                        {'range': [50, 100], 'color': "lightcoral"}],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50}}))
            
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk level
            if risk_level == "High":
                st.error(f"🚨 **Risk Level: {risk_level}** ({churn_prob:.1%})")
            else:
                st.success(f"✅ **Risk Level: {risk_level}** ({churn_prob:.1%})")
        
        with col2:
            st.subheader("🔍 Top Risk Factors")
            
            # Feature importance chart
            top_features = [feature_names[i] for i in top_indices]
            top_impacts = [abs(shap_values[i]) for i in top_indices]
            
            fig = px.bar(
                x=top_impacts,
                y=top_features,
                orientation='h',
                title="Feature Impact on Churn Prediction",
                labels={'x': 'Impact Score', 'y': 'Features'}
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Factor details
            st.write("**Impact Details:**")
            for i, idx in enumerate(top_indices):
                impact = shap_values[idx]
                feature = feature_names[idx]
                direction = "↗️" if impact > 0 else "↘️"
                st.write(f"{i+1}. {direction} {feature}: {abs(impact):.3f}")
        
        # Business recommendations
        st.subheader("💡 Business Recommendations")
        
        if churn_prob > 0.7:
            st.warning("**High Risk Customer - Immediate Action Required**")
            recommendations = [
                "🎯 Offer retention incentives or discounts",
                "📞 Schedule personal consultation call",
                "🎁 Provide loyalty rewards or upgrades",
                "📋 Conduct satisfaction survey"
            ]
        elif churn_prob > 0.5:
            st.info("**Medium Risk Customer - Monitor Closely**")
            recommendations = [
                "📧 Send targeted retention emails",
                "🔄 Offer service upgrades or add-ons",
                "📊 Monitor usage patterns closely",
                "💬 Proactive customer support"
            ]
        else:
            st.success("**Low Risk Customer - Maintain Satisfaction**")
            recommendations = [
                "😊 Continue excellent service",
                "📈 Upsell complementary services",
                "🎉 Recognize loyalty with rewards",
                "📝 Collect feedback for improvements"
            ]
        
        for rec in recommendations:
            st.write(rec)

if __name__ == "__main__":
    main()