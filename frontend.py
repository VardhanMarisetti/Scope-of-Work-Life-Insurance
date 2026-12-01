import joblib  # to use model and scaler
import pandas as pd  # receive user input in dataframe format
import streamlit as st  # to create web app
from pathlib import Path  # to get the path of the model and scaler

BASE_DIR = Path(__file__).resolve().parent  # get the path of the current file

# download the model and scaler from the artifacts folder
model = joblib.load(BASE_DIR / "artifacts/model.joblib")  # load the model
scaler_data = joblib.load(BASE_DIR / "artifacts/scaler.joblib")  # load the scaler

scaler = scaler_data["scaler"]
scale_cols = scaler_data["cols_to_scale"]

categories = {
        "Insurance_Plan" : {"Bronze": 0, "Silver": 1, "Gold": 2},
        "Region" : {"Northeast": 0, "Northwest": 1, "Southeast": 2, "Southwest": 3},
        "BMI_Category" : {"Normal": 0, "Obesity": 1, "Overweight": 2, "Underweight": 3},
        "Medical History" : {
                'No Disease' : 0,
                'Thyroid' : 5,
                'Diabetes' : 6,
                'High blood pressure' : 6,
                'Heart disease' : 8,
                'Diabetes & Thyroid' : 11,
                'Diabetes & High blood pressure' : 12,
                'Diabetes & Heart disease' : 14,
                'High blood pressure & Heart disease' : 14
                },
        "Gender" : {"Male": 1, "Female": 0},
        "Smoking_Status" : {"No Smoking": (0, 0), "Regular": (0, 1), "Occasional": (1, 0)},
        "Employment_Status" : {"Freelancer": (0, 0), "Self-Employed": (0, 1), "Salaried": (1, 0)}
        }

st.title("Premium Prediction for Health Insurance")

# receive the user data
with st.form("input"):
    age = st.number_input("Age", min_value = 18, max_value = 100, value = 20)
    region = st.selectbox("Region", categories["Region"])
    dependants = st.number_input("Number of Dependants", min_value = 0, max_value = 5, value = 0)
    bmi = st.selectbox("BMI Category", categories["BMI_Category"])
    income = st.number_input("Income", min_value = 0, max_value = 100, value = 20)
    history = st.selectbox("Medical History", categories["Medical History"])
    plan = st.selectbox("Insurance Plan", categories["Insurance_Plan"])
    gender = st.selectbox("Gender", categories["Gender"])
    smoking = st.selectbox("Smoking Status", categories["Smoking_Status"])
    employment = st.selectbox("Employment Status", categories["Employment_Status"])

    submitted = st.form_submit_button("Submit the Details")

# convert the user input into DataFrame format in such a way that your ML model understands it
if submitted:
    df_data = pd.DataFrame([{
        "Age" : age,
        "Region" : categories["Region"][region],
        "Number Of Dependants" : dependants,
        "BMI_Category" : categories["BMI_Category"][bmi],
        "Income_Lakhs" : income,
        "Medical History" : categories["Medical History"][history],
        "Insurance_Plan" : categories["Insurance_Plan"][plan],
        "Gender_Male" : categories["Gender"][gender],
        "Smoking_Status_Occasional" : categories["Smoking_Status"][smoking][0],
        "Smoking_Status_Regular" : categories["Smoking_Status"][smoking][1],
        "Employment_Status_Salaried" : categories["Employment_Status"][employment][0],
        "Employment_Status_Self-Employed" : categories["Employment_Status"][employment][1]
        }])

    df_data[scale_cols] = scaler.transform(df_data[scale_cols])
    predicted_premium = model.predict(df_data)
    st.success(f"Premium to be paid : {predicted_premium}")
