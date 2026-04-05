import streamlit as st
import joblib 
import numpy as np 

st.title("Salary Estimation App")

st.divider()

years_at_comapny = st.number_input("Enter Years at company",min_value=0,max_value=20)
satisfaction_level = st.number_input("Satisfaction Level",min_value=0.0)
average_monthly_hours = st.number_input("Average Monthly Hours",min_value=120,max_value=250)

X = [years_at_comapny,satisfaction_level,average_monthly_hours]


scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

predict_button = st.button("Press For Predicting the Salary")

st.divider()

if predict_button:
    st.balloons()
    X1 = np.array(X)

    X_array = scaler.transform([X1])

    prediction = model.predict(X_array)[0]

    st.write(f"Salary Prediction is {prediction}")

else:
    st.write(f"Please Enter the values and press to predict button")

