import streamlit as st
import numpy as np
import librosa
import joblib
import warnings
from PIL import Image

warnings.filterwarnings("ignore")

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="Respiratory Disease Detection",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- SIDEBAR ----------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/999/999986.png", width=100)
    st.title("🫁 Respiratory Disease Detector")
    st.markdown("### Developed using ML + Audio Processing")
    st.markdown("---")

    st.subheader("📘 About the Project")
    st.write(
        "This system analyzes cough sound recordings to identify potential respiratory diseases. "
        "It uses machine learning models trained on MFCC features extracted from cough audio."
    )

    st.markdown("---")
    st.subheader("🦠 Diseases it can predict:")
    st.markdown("""
    - Asthma  
    - Bronchiectasis  
    - Bronchiolitis  
    - COPD (Chronic Obstructive Pulmonary Disease)  
    - Healthy  
    - LRTI (Lower Respiratory Tract Infection)  
    - Pneumonia  
    - URTI (Upper Respiratory Tract Infection)
    """)

    st.markdown("---")
    st.caption("Created by Supriya Jadhav 👩‍💻")

# ---------- MAIN UI ----------
st.markdown(
    "<h1 style='text-align: center; color: #008080;'>Respiratory Disease Detection from Cough Sound</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Upload a cough audio file (.wav) and the system will predict the most probable respiratory condition.</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# ---------- MODEL + ENCODER LOAD ----------
model_path = "../models/ensemble_model.pkl"
scaler_path = "../models/scaler.pkl"
encoder_path = "../models/label_encoder.pkl"

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    st.success("✅ Model and encoders loaded successfully.")
except Exception as e:
    st.error(f"Error loading model: {e}")

# ---------- FILE UPLOAD ----------
uploaded_file = st.file_uploader("🎤 Upload a cough sound file (.wav)", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')
    
    # ---------- FEATURE EXTRACTION ----------
    st.info("Extracting audio features... Please wait.")
    try:
        y, sr = librosa.load(uploaded_file, sr=22050)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        features = np.mean(mfccs.T, axis=0).reshape(1, -1)
        features_scaled = scaler.transform(features)
        
        # ---------- PREDICTION ----------
        pred = model.predict(features_scaled)
        disease_name = encoder.inverse_transform(pred)[0]

        st.success(f"### 🩺 Predicted Disease: **{disease_name}**")
        st.balloons()

        # ---------- ADDITIONAL INFO ----------
        disease_info = {
            "Asthma": "A condition in which airways narrow and swell, producing extra mucus and causing difficulty breathing.",
            "Bronchiectasis": "A chronic condition that causes widening and scarring of the bronchi, leading to cough and mucus.",
            "Bronchiolitis": "A common lung infection in young children and infants that causes inflammation in the small airways.",
            "COPD": "A progressive disease that makes it hard to breathe, including chronic bronchitis and emphysema.",
            "Healthy": "No abnormal respiratory sound detected. Your lungs seem healthy!",
            "LRTI": "Infection of the lower respiratory tract, such as pneumonia or bronchitis.",
            "Pneumonia": "Infection that inflames the air sacs in one or both lungs, which may fill with fluid.",
            "URTI": "Infection affecting the upper respiratory tract, such as cold, flu, or sinusitis."
        }

        st.markdown("---")
        st.subheader("🧠 Disease Information:")
        st.write(disease_info.get(disease_name, "No information available."))

    except Exception as e:
        st.error(f"⚠️ Error processing the audio file: {e}")
else:
    st.info("👆 Please upload a cough audio file to begin diagnosis.")

# ---------- FOOTER ----------
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: grey;'>© 2025 Respiratory Disease Detection System | Powered by Streamlit & Machine Learning</p>",
    unsafe_allow_html=True
)









# import streamlit as st
# import numpy as np
# import librosa
# import joblib
# import os
# import tensorflow as tf
# from sklearn.preprocessing import StandardScaler
# import matplotlib.pyplot as plt

# # ---------------------------------------------
# # 1️⃣ PATH CONFIGURATION
# # ---------------------------------------------
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# MODEL_PATH = os.path.join(BASE_DIR, "../models/cnn_lstm_model_final.h5")
# SCALER_PATH = os.path.join(BASE_DIR, "../models/scaler.pkl")
# ENCODER_PATH = os.path.join(BASE_DIR, "../models/label_encoder.pkl")

# # ---------------------------------------------
# # 2️⃣ PAGE CONFIG
# # ---------------------------------------------
# st.set_page_config(page_title="Respiratory Disease Detection", layout="centered")
# st.title("💨 Respiratory Disease Detection using CNN + LSTM")
# st.write("Upload a cough or breath sound file to predict respiratory diseases such as COPD, Pneumonia, Asthma, etc.")

# # ---------------------------------------------
# # 3️⃣ LOAD MODEL, SCALER, LABEL ENCODER
# # ---------------------------------------------
# @st.cache_resource
# def load_artifacts():
#     try:
#         model = tf.keras.models.load_model(MODEL_PATH)
#         scaler = joblib.load(SCALER_PATH)
#         encoder = joblib.load(ENCODER_PATH)
#         st.success("✅ Model and supporting files loaded successfully!")
#         return model, scaler, encoder
#     except Exception as e:
#         st.error(f"❌ Error loading model artifacts: {e}")
#         return None, None, None

# model, scaler, label_encoder = load_artifacts()

# # ---------------------------------------------
# # 4️⃣ FEATURE EXTRACTION FUNCTION
# # ---------------------------------------------
# def extract_features(audio_file):
#     try:
#         y, sr = librosa.load(audio_file, sr=None)
#         st.info(f"🔊 Audio loaded successfully! Duration: {librosa.get_duration(y=y, sr=sr):.2f}s")

#         # Extract MFCCs
#         mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
#         mfcc_scaled = np.mean(mfcc.T, axis=0)

#         # Optional: Extract more features
#         zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))
#         chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
#         rms = np.mean(librosa.feature.rms(y=y))
#         spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))

#         features = np.hstack([mfcc_scaled, zcr, chroma, rms, spec_centroid])
#         return features.reshape(1, -1)
#     except Exception as e:
#         st.error(f"⚠️ Error extracting features: {e}")
#         return None

# # ---------------------------------------------
# # 5️⃣ PREDICTION FUNCTION
# # ---------------------------------------------
# def predict_disease(features):
#     try:
#         scaled_features = scaler.transform(features)
#         reshaped = np.expand_dims(scaled_features, axis=2)  # For LSTM input
#         predictions = model.predict(reshaped)
#         predicted_label = np.argmax(predictions, axis=1)
#         disease_name = label_encoder.inverse_transform(predicted_label)[0]
#         confidence = np.max(predictions)
#         return disease_name, confidence
#     except Exception as e:
#         st.error(f"❌ Prediction error: {e}")
#         return None, None

# # ---------------------------------------------
# # 6️⃣ FILE UPLOAD SECTION
# # ---------------------------------------------
# uploaded_file = st.file_uploader("📤 Upload an audio file (.wav)", type=["wav"])

# if uploaded_file is not None:
#     st.audio(uploaded_file, format="audio/wav")

#     with st.spinner("Extracting features..."):
#         features = extract_features(uploaded_file)

#     if features is not None and model is not None:
#         with st.spinner("Predicting disease..."):
#             disease, confidence = predict_disease(features)

#         if disease:
#             st.success(f"✅ Predicted Disease: **{disease}**")
#             st.metric(label="Confidence", value=f"{confidence*100:.2f}%")

#             # Visualization: Confidence bar
#             fig, ax = plt.subplots()
#             ax.bar(["Confidence"], [confidence], color="skyblue")
#             ax.set_ylim(0, 1)
#             ax.set_ylabel("Probability")
#             st.pyplot(fig)

# # ---------------------------------------------
# # 7️⃣ ABOUT SECTION
# # ---------------------------------------------
# st.markdown("---")
# st.subheader("ℹ️ About This Project")
# st.write("""
# This system uses **CNN + LSTM** deep learning model trained on the **ICBHI 2017 Respiratory Sound Database**  
# to detect respiratory diseases such as:
# - **COPD (Chronic Obstructive Pulmonary Disease)**
# - **Pneumonia**
# - **Asthma**
# - **Bronchiectasis**
# - **Healthy Subjects**

# 🧠 **CNN** captures frequency-time patterns from MFCCs.  
# 🔁 **LSTM** captures temporal variations in the sound signal.

# Developed using **Python, TensorFlow, Librosa, Streamlit, and Scikit-learn**.
# """)



