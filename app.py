import streamlit as st
import pandas as pd
import pickle
import numpy as np


with open('model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)
with open('preprocessor.pkl', 'rb') as pre_file:
    preprocessor = pickle.load(pre_file)



st.title("Bank Defaulter Predictor")
st.markdown("---")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("👤 Client Profile")
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        job = st.selectbox("Job", 
                                ['admin.', 
                                 'blue-collar', 
                                 'entrepreneur', 
                                 'housemaid', 
                                 'management', 
                                 'retired', 
                                 'self-employed', 
                                 'services', 
                                 'student', 
                                 'technician', 
                                 'unemployed', 
                                 'unknown'])
        
        marital = st.selectbox("Marital Status", 
                                ['married', 
                                'single', 
                                'divorced'])
        
        education = st.selectbox("Education", 
                                ['primary', 
                                'secondary', 
                                'tertiary', 
                                'unknown'])

    with col2:
        st.subheader("Financials")

        salary = st.number_input("Annual Salary", 
                                 value=50000)

        balance = st.number_input("Account Balance", 
                                  value=1000)
        
        housing = st.selectbox("Has Housing Loan?", 
                               ['yes', 
                                'no'])
        
        loan = st.selectbox("Has Personal Loan?", 
                            ['yes', 
                             'no'])
        
        default = st.selectbox("Has Credit Default?", 
                               ['yes', 
                                'no'])

    with col3:
        st.subheader("Campaign")

        contact = st.selectbox("Contact Method", 
                               ['cellular', 
                                'telephone', 
                                'unknown'])
        
        day = st.slider("Last Contact Day of Month", 1, 31, 15)
        
 
        month_map = {
            'jan': 1, 
            'feb': 2, 
            'mar': 3, 
            'apr': 4, 
            'may': 5, 
            'jun': 6,
            'jul': 7, 
            'aug': 8, 
            'sep': 9, 
            'oct': 10, 
            'nov': 11, 
            'dec': 12
        }

        display_months = list(month_map.keys())
        selected_month_str = st.selectbox("Last Contact Month", 
                                          display_months, index=4) 

        campaign = st.number_input("Contacts during this Campaign", 
                                   min_value=1, 
                                   value=1)
        
        pdays = st.number_input("Days since last contact (-1 if never)", 
                                value=-1)
        
        previous = st.number_input("Previous Contacts", 
                                   value=0)
        
        poutcome = st.selectbox("Outcome of Previous Campaign", 
                                ['unknown', 
                                 'failure', 
                                 'other', 
                                 'success'])
        
        targeted = st.selectbox("Was the customer targeted before?", 
                                ['yes', 
                                 'no'])
        
        duration_numeric = st.slider("Call Duration in secs ", 
                                     15, 
                                     600, 
                                     261)

    submit = st.form_submit_button("Predict Subscription Response", 
                                   type="primary")

if submit:
    
    input_dict = {
        'age': [age], 
        'salary': [salary], 
        'balance': [balance],
        'marital': [marital], 
        'targeted': [targeted], 
        'default': [default],
        'housing': [housing], 
        'loan': [loan], 
        'contact': [contact],
        'day': [day], 
        'month_val': [selected_month_str], 
        'campaign': [campaign],
        'pdays': [pdays], 
        'previous': [previous], 
        'poutcome': [poutcome],
        'job': [job], 
        'education': [education], 
        'duration_numeric': [duration_numeric]
    }
    
    input_df = pd.DataFrame(input_dict)
    
    processed_data = preprocessor.transform(input_df)
    prediction = model.predict(processed_data)

    
    st.divider()
    st.subheader("Prediction Results")
    
    
    result_val = prediction[0]
    
    if result_val == 'yes' or result_val == 1:
        st.success("🎉 **High Probability:** The customer is not likely to defal!")
        st.balloons()
    else:
        st.warning("⚠️ **Low Probability:** The customer is unlikely to subscribe.")
        