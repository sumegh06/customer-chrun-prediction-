import streamlit as st
import pandas as pd
import pickle

# Load saved model
with open('model.pkl', 'rb') as f:
    saved_data = pickle.load(f)

model = saved_data['model']
scaler = saved_data['scaler']
label_encoders = saved_data['label_encoders']
columns = saved_data['columns']

# App Title
st.set_page_config(page_title="Customer Churn Classifier", layout="centered")
st.title("📊 Customer Churn Prediction App")

st.markdown("""
Welcome!  
This app predicts whether a customer is likely to **Churn (leave)** based on their details.  
You can either:
1. Enter values manually  
2. Upload a CSV file for multiple predictions
""")

# Sidebar input type selection
st.sidebar.header("Input Options")
input_mode = st.sidebar.radio("Choose input method:", ["Manual Input", "Upload CSV"])

# Preprocessing function
def preprocess_input(df):
    for col, le in label_encoders.items():
        if col in df.columns:
            # Handle unknown categories
            df[col] = df[col].map(lambda x: x if x in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col])
    return scaler.transform(df)

# Manual Input
if input_mode == "Manual Input":
    st.sidebar.subheader("Enter Customer Details:")
    
    tenure = st.sidebar.number_input("Tenure (in months):", min_value=0, max_value=72, value=12)
    monthly_charges = st.sidebar.number_input("Monthly Charges:", min_value=0.0, max_value=200.0, value=70.0)
    contract = st.sidebar.selectbox("Contract Type:", ["Month-to-month", "One year", "Two year"])

    # Prepare input dataframe
    input_df = pd.DataFrame({
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'Contract': [contract]
    })

    # Ensure column order matches training data
    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[columns]

    # Prediction
    X_processed = preprocess_input(input_df)
    prob = model.predict_proba(X_processed)[0][1]

    # Display result
    st.subheader("Prediction Result")
    st.metric(label="Churn Probability", value=f"{prob*100:.2f}%")
    if prob > 0.5:
        st.error("⚠️ This customer is **likely to churn**!")
    else:
        st.success("✅ This customer is **likely to stay**.")

# CSV Upload Option
else:
    uploaded_file = st.file_uploader("Upload a CSV file:", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        # Ensure missing columns are added
        for col in columns:
            if col not in df.columns:
                df[col] = 0
        df = df[columns]

        # Predictions
        X_processed = preprocess_input(df)
        probs = model.predict_proba(X_processed)[:, 1]
        df['Churn Probability (%)'] = (probs * 100).round(2)

        st.subheader("Prediction Results")
        st.dataframe(df)
