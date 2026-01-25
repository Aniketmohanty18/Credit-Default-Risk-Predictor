import streamlit as st
import joblib
import pandas as pd

# Load model and columns
model = joblib.load('risk_model.pkl')
model_columns = joblib.load('model_columns.pkl')

st.title("Loan Default Risk Predictor")

st.write("""
Enter the applicant's information below to predict the probability of loan default.
""")

# Create input fields for each feature
input_data = {}
for col in model_columns:
    # You can customize input types based on your features
    input_data[col] = st.number_input(col, value=0.0)

if st.button("Predict"):
    input_df = pd.DataFrame([input_data], columns=model_columns)
    proba = model.predict_proba(input_df)[:, 1][0]
    prediction = int(proba > 0.5)
    st.write(f"**Default Probability:** {proba:.2%}")
    st.write("**Prediction:**", "Default" if prediction else "No Default")
