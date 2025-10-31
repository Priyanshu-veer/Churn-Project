import streamlit as st
import pandas as pd
import sklearn
import pickle

model = pickle.load(open('Churn_model.pkl','rb'))
scaler = pickle.load(open('scaler.pkl','rb'))

st.title("Telecom Churn Prediction")


contract = st.selectbox("Contract Type", [0, 1, 2], format_func=lambda x: ["Month-to-month", "One year", "Two year"][x])
tenure = st.number_input("Tenure (in months)", min_value=0, max_value=72, step=1)
monthlycharges = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, step=0.1)
internetservice = st.selectbox("Internet Service", [0, 1, 2], format_func=lambda x: ["DSL", "Fiber optic", "No"][x])
techsupport = st.selectbox("Tech Support", [0, 1], format_func=lambda x: ["No", "Yes"][x])
onlinesecurity = st.selectbox("Online Security", [0, 1], format_func=lambda x: ["No", "Yes"][x])
paymentmethod = st.selectbox("Payment Method", [0, 1, 2], format_func=lambda x: ["Bank transfer", "Credit card","Manual"][x])
paperlessbilling = st.selectbox("Paperless Billing", [0, 1], format_func=lambda x: ["No", "Yes"][x])

if st.button("🔮 Predict Churn"):
    # Prepare input data
    user_data = pd.DataFrame([{
        'Contract': contract,
        'Tenure': tenure,
        'MonthlyCharges': monthlycharges,
        'InternetService': internetservice,
        'TechSupport': techsupport,
        'OnlineSecurity': onlinesecurity,
        'PaymentMethod': paymentmethod,
        'PaperlessBilling': paperlessbilling
    }])

    # Scale input
    user_scaled = scaler.transform(user_data)

    # Predict
    prediction = model.predict(user_scaled)[0]
    probability = model.predict_proba(user_scaled)[0][1]

    result = "✅ Not likely to churn" if prediction == 0 else "⚠️ Likely to churn"
    st.subheader(result)
    st.write(f"**Churn Probability:** {probability:.2%}")
