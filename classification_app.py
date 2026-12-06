import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("classification_model.joblib")


model = load_model()

# ---------- header ----------
st.title("❤️ Heart Disease Prediction")
st.write(
    "This app predicts whether a patient is likely to have heart disease, using a logistic "
    "regression model trained on the **UCI Heart Disease (Cleveland)** dataset (303 patients)."
)

st.info(
    "**How to use:** enter the patient's values below, then click **Predict**. "
    "The app shows the predicted class and the probability of heart disease."
)

# ---------- user inputs ----------
st.subheader("Patient information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (years)", min_value=20, max_value=100, value=55, step=1)
    sex = st.selectbox("Sex", options=[1, 0],
                       format_func=lambda x: "Male" if x == 1 else "Female")
    cp = st.selectbox("Chest pain type", options=[1, 2, 3, 4],
                      format_func=lambda x: {1: "Typical angina", 2: "Atypical angina",
                                             3: "Non-anginal pain", 4: "Asymptomatic"}[x])
    trestbps = st.number_input("Resting blood pressure (mm Hg)", min_value=80, max_value=220,
                               value=130, step=1)
    chol = st.number_input("Serum cholesterol (mg/dl)", min_value=100, max_value=600,
                           value=240, step=1)
    fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", options=[0, 1],
                       format_func=lambda x: "Yes" if x == 1 else "No")
    restecg = st.selectbox("Resting ECG result", options=[0, 1, 2],
                           format_func=lambda x: {0: "Normal", 1: "ST-T wave abnormality",
                                                  2: "Left ventricular hypertrophy"}[x])

with col2:
    thalach = st.number_input("Maximum heart rate reached (bpm)", min_value=60, max_value=220,
                              value=150, step=1)
    exang = st.selectbox("Exercise-induced angina", options=[0, 1],
                         format_func=lambda x: "Yes" if x == 1 else "No")
    oldpeak = st.number_input("ST depression induced by exercise (oldpeak)", min_value=0.0,
                              max_value=7.0, value=1.0, step=0.1, format="%.1f")
    slope = st.selectbox("Slope of peak exercise ST segment", options=[1, 2, 3],
                         format_func=lambda x: {1: "Upsloping", 2: "Flat", 3: "Downsloping"}[x])
    ca = st.selectbox("Number of major vessels colored by fluoroscopy", options=[0, 1, 2, 3])
    thal = st.selectbox("Thalassemia (thal)", options=[3, 6, 7],
                        format_func=lambda x: {3: "Normal", 6: "Fixed defect",
                                               7: "Reversible defect"}[x])

# same column names the model was trained on
input_df = pd.DataFrame([{
    "age": age, "trestbps": trestbps, "chol": chol, "thalach": thalach,
    "oldpeak": oldpeak, "ca": ca, "sex": sex, "cp": cp, "fbs": fbs,
    "restecg": restecg, "exang": exang, "slope": slope, "thal": thal,
}])

# ---------- prediction ----------
if st.button("Predict", type="primary"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0, 1]

    st.subheader("Result")
    if prediction == 1:
        st.error(f"**Heart disease likely** (probability: {probability:.0%})")
    else:
        st.success(f"**No heart disease likely** (probability of heart disease: {probability:.0%})")
    st.progress(float(probability))

st.caption(
    "For educational purposes only (BDA700 Project Milestone 2, Ashad Masood and Abdulrahman). "
    "This app is not a medical diagnosis tool."
)
