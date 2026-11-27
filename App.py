import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download

# Load trained model
@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="Humerashaikh/Diabetes-prediction_model",
        filename="best_diabetes_model.pkl"
    )
    import joblib
    return joblib.load(model_path)

model = load_model()

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered"
)

# Application heading
st.title("🩺 Diabetes Prediction System")

st.write(
    "Enter the patient information below "
    "to predict the possibility of diabetes."
)

st.divider()

# Patient information form
st.subheader("Patient Information")

# Gender
gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

# Age
age = st.number_input(
    "Age",
    min_value=0.0,
    max_value=100.0,
    value=30.0
)

# Hypertension
hypertension = st.selectbox(
    "Hypertension",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

# Heart disease
heart_disease = st.selectbox(
    "Heart Disease",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

# Smoking history
smoking_history = st.selectbox(
    "Smoking History",
    [
        "never",
        "No Info",
        "current",
        "former",
        "ever",
        "not current"
    ]
)

# BMI
bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=70.0,
    value=25.0
)

# HbA1c
hba1c = st.number_input(
    "HbA1c Level",
    min_value=3.0,
    max_value=15.0,
    value=5.5
)

# Blood glucose
glucose = st.number_input(
    "Blood Glucose Level",
    min_value=50,
    max_value=400,
    value=100
)

st.divider()

# Prediction button
if st.button("Predict Diabetes", use_container_width=True):

    # Create input dataframe
    new_patient = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose
    }])

    # Make prediction
    prediction = model.predict(new_patient)

    # Calculate probability
    probability = model.predict_proba(new_patient)

    diabetes_probability = probability[0][1] * 100

    # Display result
    st.subheader("Prediction Result")

    if prediction[0] == 1:

        st.error("⚠️ Prediction: Diabetes")

        st.write(
            "The model predicts the diabetes class."
        )

    else:

        st.success("✅ Prediction: No Diabetes")

        st.write(
            "The model predicts the non-diabetes class."
        )

    # Display probabilities
    st.subheader("Prediction Probability")

    st.write(
        "Probability of Diabetes:",
        round(diabetes_probability, 2),
        "%"
    )

    st.progress(float(probability[0][1]))

    st.write(
        "Probability of No Diabetes:",
        round(probability[0][0] * 100, 2),
        "%"
    )

    st.info(
        "This application is an educational machine learning "
        "project. Predictions are not medical diagnoses. "
        "Consult a qualified healthcare professional for "
        "diabetes screening and diagnosis."
    )
