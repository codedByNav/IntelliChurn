import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(page_title="IntelliChurn — Customer Churn Predictor", page_icon="assets/logo.png")
st.title("🤖 IntelliChurn — Customer Retention Predictor")
st.markdown("**Predict churn • Explain predictions • Recommend retention actions**")


# Load model
model = joblib.load("models/final_model.pkl")

# Load threshold
try:
    with open("models/threshold.json", "r") as f:
        data = json.load(f)
        best_threshold = data.get("best_threshold", 0.5)
except:
    best_threshold = 0.5

st.write(f"**Using Threshold:** {best_threshold}")

# Recommendation rules
def recommend_actions(customer_row):
    actions = []
    if customer_row.get("tenure", 999) < 6:
        actions.append("Win-back: 20% discount for 3 months")
    if customer_row.get("MonthlyCharges", 0) > 80:
        actions.append("Offer bundle/discount")
    if customer_row.get("Contract", 1) == 0:
        actions.append("Offer multi-month/annual discount")
    if customer_row.get("TechSupport", 1) == 0:
        actions.append("Proactive tech-support outreach")
    return actions


st.subheader("📤 Upload Customer CSV")
uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)

    # Predict churn probability
    probs = model.predict_proba(df)[:, 1]
    df["churn_probability"] = probs
    df["prediction"] = (df["churn_probability"] >= best_threshold).astype(int)

    st.subheader("📊 Prediction Output")
    st.dataframe(df)

    st.subheader("📝 Recommendations")
    df["recommendations"] = df.apply(lambda r: recommend_actions(r.to_dict()), axis=1)
    st.dataframe(df[["churn_probability", "prediction", "recommendations"]])
else:
    st.info("Upload a CSV file to start predictions.")





