import streamlit as st
import numpy as np
import joblib

# Load trained model, scaler, and PCA
model = joblib.load("model.pkl")
pca = joblib.load("pca.pkl")
scaler = joblib.load("scaler.pkl")

# Set page config
st.set_page_config(page_title="Breast Cancer Predictor", layout="centered")

st.title("🔬 Breast Cancer Prediction App")
st.markdown("Enter tumor feature values to predict if it's **Benign (0)** or **Malignant (1)**.")

# Input fields (30 features)
feature_names = [
    'mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness',
    'mean compactness', 'mean concavity', 'mean concave points', 'mean symmetry',
    'mean fractal dimension', 'radius error', 'texture error', 'perimeter error',
    'area error', 'smoothness error', 'compactness error', 'concavity error',
    'concave points error', 'symmetry error', 'fractal dimension error',
    'worst radius', 'worst texture', 'worst perimeter', 'worst area',
    'worst smoothness', 'worst compactness', 'worst concavity',
    'worst concave points', 'worst symmetry', 'worst fractal dimension'
]

inputs = []
with st.form("input_form"):
    for i in range(0, len(feature_names), 3):
        cols = st.columns(3)
        for j in range(3):
            if i + j < len(feature_names):
                val = cols[j].number_input(feature_names[i + j], min_value=0.0, step=0.1)
                inputs.append(val)
    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        X = np.array(inputs).reshape(1, -1)
        X_scaled = scaler.transform(X)
        X_pca = pca.transform(X_scaled)
        prediction = model.predict(X_pca)[0]
        prob = model.predict_proba(X_pca)[0][1]
        
        st.success(f"🎯 Prediction: {'Malignant (1)' if prediction == 1 else 'Benign (0)'}")
        st.info(f"🧪 Probability of Malignant: {prob:.2%}")
    except Exception as e:
        st.error(f"Error: {str(e)}")
