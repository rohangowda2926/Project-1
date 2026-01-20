import requests
import json

# Sample customer data for testing
test_customer = {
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

def test_api():
    base_url = "http://localhost:8000"
    
    # Test health endpoint
    print("Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"Health Status: {response.json()}")
    except:
        print("❌ API not running. Start with: uvicorn main:app --reload")
        return
    
    # Test prediction endpoint
    print("\nTesting prediction endpoint...")
    try:
        response = requests.post(f"{base_url}/predict", json=test_customer)
        result = response.json()
        
        print(f"✅ Prediction Result:")
        print(f"   Churn Probability: {result['churn_probability']}")
        print(f"   Risk Level: {result['risk_level']}")
        print(f"   Top Factors:")
        for factor in result['top_factors']:
            print(f"     - {factor['feature']}: {factor['impact']:.3f}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_api()