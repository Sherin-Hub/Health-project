import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# =========================================
# TITLE
# =========================================

st.title("🩺 Diabetes Prediction App")

st.write("Enter patient details to predict diabetes")

# =========================================
# LOAD DATASET
# =========================================

df = pd.read_csv("diabetes.csv")

# =========================================
# FEATURES AND TARGET
# =========================================

X = df.drop(columns=['Outcome'])

y = df['Outcome']

# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================
# TRAIN MODEL
# =========================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# =========================================
# USER INPUTS
# =========================================

st.header("Enter Patient Details")

pregnancies = st.number_input("Pregnancies", value=1)

glucose = st.number_input("Glucose Level", value=120)

blood_pressure = st.number_input("Blood Pressure", value=70)

skin_thickness = st.number_input("Skin Thickness", value=20)

insulin = st.number_input("Insulin Level", value=80)

bmi = st.number_input("BMI", value=25.0)

dpf = st.number_input("Diabetes Pedigree Function", value=0.5)

age = st.number_input("Age", value=30)

# =========================================
# PREDICT BUTTON
# =========================================

if st.button("Predict"):

    input_data = np.array([[

        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age

    ]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:

        st.error("🩺 Person is Diabetic")

    else:

        st.success("✅ Person is Not Diabetic")