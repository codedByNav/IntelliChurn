import pandas as pd
import joblib

def predict_churn(input_data):
    # Load trained model
    model = joblib.load("models/model.pkl")

    # Convert input data into DataFrame
    df = pd.DataFrame([input_data])

    # Predict churn
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return prediction, probability


if __name__ == "__main__":
    sample_customer = {
        "gender": 1,
        "SeniorCitizen": 0,
        "Partner": 1,
        "Dependents": 0,
        "tenure": 12,
        "PhoneService": 1,
        "MultipleLines": 0,
        "InternetService": 1,
        "OnlineSecurity": 0,
        "OnlineBackup": 1,
        "DeviceProtection": 0,
        "TechSupport": 1,
        "StreamingTV": 1,
        "StreamingMovies": 1,
        "Contract": 0,
        "PaperlessBilling": 1,
        "PaymentMethod": 2,
        "MonthlyCharges": 70.85,
        "TotalCharges": 900,
    }

    prediction, probability = predict_churn(sample_customer)
    print("Churn Prediction:", prediction)
    print("Churn Probability:", probability)
