import streamlit as st
import joblib
import numpy as np

# Load trained model, scaler, and label encoder
@st.cache_data
def load_model_and_scalers():
    try:
        model = joblib.load("best_model.sav")
        scaler = joblib.load("scaler.sav")
        y_encoder = joblib.load("y_encoder.sav")
        return model, scaler, y_encoder
    except FileNotFoundError:
        st.error("Model files not found. Please train the model first.")
        return None, None, None

model, scaler, y_encoder = load_model_and_scalers()

# Set Background Image and Text Styling
page_bg_img = '''
<style>
.stApp {
    background-image: url("https://media.istockphoto.com/id/1140559999/photo/sleepless-woman-suffering-from-insomnia-sleep-apnea-or-stress-tired-and-exhausted-lady.jpg?s=612x612&w=0&k=20&c=9G4KANzGW2IYgtC_eSIJqXj33YBiqgOoJdf33wFPlxA=");
    background-size: cover;
}
h1, h2, h3, h4, h5, h6, label, .stMarkdown {
    color: white !important;
}
.pred-label {
    color: white !important;
    font-size: 22px;
    font-weight: bold;
}
</style>
'''
st.markdown(page_bg_img, unsafe_allow_html=True)

# Title
st.title("Sleep Disorder Prediction App")

# User Inputs
age = st.number_input("Age", min_value=10, max_value=100, value=30)
gender = st.selectbox("Gender", ["Male", "Female"])
occupation = st.selectbox("Occupation", ["Software Engineer", "Doctor", "Sales Representative", "Teacher", "Nurse", "Engineer", "Accountant", "Scientist", "Lawyer", "Salesperson", "Manager"])
sleep_duration = st.slider("Sleep Duration (hours)", 3.0, 10.0, step=0.1, value=7.0)
quality_of_sleep = st.slider("Quality of Sleep (1-10)", 1, 10, value=6)
physical_activity = st.slider("Physical Activity Level (0-100)", 0, 100, value=50)
stress_level = st.slider("Stress Level (1-10)", 1, 10, value=5)
bmi_category = st.selectbox("BMI Category", ["Underweight", "Normal", "Overweight", "Obese"])
blood_pressure = st.text_input("Blood Pressure (e.g., 120/80)", "120/80")
heart_rate = st.number_input("Heart Rate", min_value=40, max_value=150, value=75)
daily_steps = st.number_input("Daily Steps", min_value=100, max_value=20000, value=5000)

# Encode categorical variables
gender = 1 if gender == "Male" else 0
bmi_mapping = {"Underweight": 0, "Normal": 1, "Overweight": 2, "Obese": 3}
bmi_category = bmi_mapping[bmi_category]

# Encode occupation
occupations_list = ["Software Engineer", "Doctor", "Sales Representative", "Teacher", "Nurse", "Engineer", "Accountant", "Scientist", "Lawyer", "Salesperson", "Manager"]
occupation_mapping = {occ: idx for idx, occ in enumerate(occupations_list)}
occupation_encoded = occupation_mapping.get(occupation, -1)

# Convert blood pressure
def preprocess_bp(bp):
    try:
        sys, dia = map(int, bp.split("/"))
        return (sys + dia) / 2
    except:
        return 120  # Default BP

blood_pressure = preprocess_bp(blood_pressure)

# Feature array
features = np.array([age, gender, occupation_encoded, sleep_duration, quality_of_sleep,
                     physical_activity, stress_level, bmi_category, blood_pressure, heart_rate, daily_steps]).reshape(1, -1)

# Scale features
if model is not None and scaler is not None:
    features_scaled = scaler.transform(features)

# Predict with probability-based adjustment
if st.button("Predict Sleep Disorder"):
    if model is not None and y_encoder is not None:
        proba = model.predict_proba(features_scaled)[0]
        predicted_class = np.argmax(proba)
        confidence = proba[predicted_class]

        # Adjust threshold to avoid false "None" predictions
        if confidence < 0.5:
            predicted_class = np.argsort(proba)[-2]  # Choose second-best option if confidence is low

        result = y_encoder.inverse_transform([predicted_class])[0]

        st.markdown(f'<p class="pred-label">Predicted Sleep Disorder: {result} (Confidence: {confidence:.2f})</p>', unsafe_allow_html=True)

        # Debugging Information
        st.write("Prediction Details:")
        st.write(f"Raw Model Prediction: {predicted_class}")
        st.write(f"Class Probabilities: {proba}")

    else:
        st.error("Model not loaded. Train the model first.")
