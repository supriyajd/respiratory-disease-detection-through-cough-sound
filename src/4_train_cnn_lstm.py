# # ============================================================
# # File: 4_train_cnn_lstm.py
# # Description: Train a hybrid CNN + LSTM model for respiratory
# #              disease detection using extracted MFCC features.
# # ============================================================

# import os
# import numpy as np
# import pandas as pd
# import joblib
# import warnings
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import (
#     Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Flatten
# )
# from tensorflow.keras.callbacks import EarlyStopping
# from tensorflow.keras.optimizers import Adam

# warnings.filterwarnings("ignore")

# # ------------------------------------------------------------
# # 1️⃣ Load the preprocessed dataset
# # ------------------------------------------------------------
# print("🔹 Loading dataset...")

# dataset_path = "../respiratory_features.csv"   # adjust if your CSV path differs
# df = pd.read_csv(dataset_path)

# print(f"✅ Data loaded successfully! Shape: {df.shape}")

# # Drop filename column if present
# if 'filename' in df.columns:
#     df.drop('filename', axis=1, inplace=True)
#     print("🧾 Dropped non-numeric column: 'filename'")

# # ------------------------------------------------------------
# # 2️⃣ Encode target labels and scale numerical features
# # ------------------------------------------------------------
# print("🔹 Encoding labels and scaling features...")

# X = df.drop('label', axis=1)
# y = df['label']

# # Encode labels
# le = LabelEncoder()
# y_encoded = le.fit_transform(y)

# # Scale features
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# # Save encoder and scaler for app usage
# joblib.dump(le, "../models/label_encoder.pkl")
# joblib.dump(scaler, "../models/scaler.pkl")
# print("✅ Label encoder and scaler saved!")

# # ------------------------------------------------------------
# # 3️⃣ Train-test split (handle imbalance errors)
# # ------------------------------------------------------------
# try:
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_scaled, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
#     )
# except ValueError:
#     print("⚠️ Some classes too small for stratified split — using random split.")
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_scaled, y_encoded, test_size=0.2, random_state=42
#     )

# # ------------------------------------------------------------
# # 4️⃣ Reshape input for CNN + LSTM
# # ------------------------------------------------------------
# X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
# X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# print(f"✅ Data reshaped for CNN-LSTM: {X_train.shape}")

# # ------------------------------------------------------------
# # 5️⃣ Build CNN + LSTM Model
# # ------------------------------------------------------------
# print("🔹 Building CNN + LSTM model...")

# model = Sequential([
#     Conv1D(64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),
#     MaxPooling1D(pool_size=2),
#     Dropout(0.3),

#     Conv1D(128, kernel_size=3, activation='relu'),
#     MaxPooling1D(pool_size=2),
#     Dropout(0.3),

#     LSTM(64, return_sequences=False),
#     Dropout(0.3),

#     Dense(64, activation='relu'),
#     Dropout(0.2),

#     Dense(len(np.unique(y_encoded)), activation='softmax')
# ])

# model.compile(
#     optimizer=Adam(learning_rate=0.001),
#     loss='sparse_categorical_crossentropy',
#     metrics=['accuracy']
# )

# model.summary()

# # ------------------------------------------------------------
# # 6️⃣ Train the Model
# # ------------------------------------------------------------
# print("🔹 Training model...")

# early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# history = model.fit(
#     X_train, y_train,
#     epochs=50,
#     batch_size=32,
#     validation_data=(X_test, y_test),
#     callbacks=[early_stop],
#     verbose=1
# )

# # ------------------------------------------------------------
# # 7️⃣ Save Model
# # ------------------------------------------------------------
# os.makedirs("../models", exist_ok=True)
# model.save("../models/cnn_lstm_model.h5")   # preferred format
# print("✅ CNN + LSTM model saved successfully as cnn_lstm_model.keras")

# # ------------------------------------------------------------
# # 8️⃣ Evaluate Model
# # ------------------------------------------------------------
# print("🔹 Evaluating model...")
# loss, accuracy = model.evaluate(X_test, y_test)
# print(f"🏁 Test Accuracy: {accuracy * 100:.2f}% | Test Loss: {loss:.4f}")

# print("🎉 Training and evaluation completed successfully!")














# """
# 4_train_cnn_lstm.py
# -----------------------------------
# This script trains a hybrid CNN + LSTM model on respiratory sound features
# and saves the trained model, scaler, and label encoder for later use in the Streamlit app.
# """

# # -------------------------------------------------
# # 1️⃣ IMPORTS
# # -------------------------------------------------
# import numpy as np
# import pandas as pd
# import os
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# import joblib
# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import (
#     Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Flatten
# )
# from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# # -------------------------------------------------
# # 2️⃣ PATH CONFIGURATION
# # -------------------------------------------------
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# DATASET_PATH = os.path.join(BASE_DIR, "../respiratory_features.csv")

# MODELS_DIR = os.path.join(BASE_DIR, "../models")
# MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "cnn_lstm_model_final.h5")
# SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
# ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")

# # -------------------------------------------------
# # 3️⃣ ENSURE MODELS DIRECTORY EXISTS
# # -------------------------------------------------
# if not os.path.exists(MODELS_DIR):
#     os.makedirs(MODELS_DIR)
#     print(f"📁 Created missing folder: {MODELS_DIR}")

# # -------------------------------------------------
# # 4️⃣ LOAD DATASET
# # -------------------------------------------------
# print("🔹 Loading dataset...")
# df = pd.read_csv(DATASET_PATH)
# print(f"✅ Data loaded successfully! Shape: {df.shape}")

# # Drop non-numeric columns
# if "filename" in df.columns:
#     df.drop(columns=["filename"], inplace=True)
#     print("🧾 Dropped non-numeric column: 'filename'")

# # -------------------------------------------------
# # 5️⃣ PREPROCESSING
# # -------------------------------------------------
# X = df.drop(columns=["label"]).values
# y = df["label"].values

# # Encode labels
# label_encoder = LabelEncoder()
# y_encoded = label_encoder.fit_transform(y)

# # Save label encoder
# joblib.dump(label_encoder, ENCODER_PATH)
# print("✅ Label encoder saved!")

# # Scale features
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# # Save scaler
# joblib.dump(scaler, SCALER_PATH)
# print("✅ Scaler saved!")

# # Check if smallest class has fewer than 2 samples
# label_counts = pd.Series(y_encoded).value_counts()
# min_class_count = label_counts.min()

# if min_class_count < 2:
#     print("⚠️ Some classes too small for stratified split — using random split.")
#     stratify_option = None
# else:
#     stratify_option = y_encoded

# X_train, X_test, y_train, y_test = train_test_split(
#     X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=stratify_option
# )
# print("✅ Data split completed!")

# # -------------------------------------------------
# # 6️⃣ RESHAPE FOR CNN + LSTM
# # -------------------------------------------------
# # CNN and LSTM expect 3D input: (samples, timesteps, features)
# X_train = np.expand_dims(X_train, axis=2)
# X_test = np.expand_dims(X_test, axis=2)

# num_classes = len(np.unique(y_encoded))
# print(f"🔢 Number of classes: {num_classes}")

# # -------------------------------------------------
# # 7️⃣ MODEL BUILDING
# # -------------------------------------------------
# print("🧠 Building CNN + LSTM model...")

# model = Sequential([
#     Conv1D(128, 3, activation='relu', input_shape=(X_train.shape[1], 1)),
#     MaxPooling1D(pool_size=2),
#     Dropout(0.3),

#     Conv1D(64, 3, activation='relu'),
#     MaxPooling1D(pool_size=2),
#     Dropout(0.3),

#     LSTM(128, return_sequences=False),
#     Dropout(0.3),

#     Dense(64, activation='relu'),
#     Dropout(0.2),

#     Dense(num_classes, activation='softmax')
# ])

# model.compile(
#     optimizer='adam',
#     loss='sparse_categorical_crossentropy',
#     metrics=['accuracy']
# )

# model.summary()

# # -------------------------------------------------
# # 8️⃣ CALLBACKS
# # -------------------------------------------------
# callbacks = [
#     EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
#     ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
# ]

# # -------------------------------------------------
# # 9️⃣ TRAIN MODEL
# # -------------------------------------------------
# print("🚀 Training model...")
# history = model.fit(
#     X_train, y_train,
#     epochs=40,
#     batch_size=16,
#     validation_data=(X_test, y_test),
#     callbacks=callbacks,
#     verbose=1
# )

# # -------------------------------------------------
# # 🔟 SAVE FINAL MODEL
# # -------------------------------------------------
# model.save(MODEL_SAVE_PATH)
# print(f"✅ Final model saved at: {MODEL_SAVE_PATH}")

# # -------------------------------------------------
# # 1️⃣1️⃣ EVALUATE MODEL
# # -------------------------------------------------
# loss, acc = model.evaluate(X_test, y_test)
# print(f"📊 Test Accuracy: {acc*100:.2f}%")

# # -------------------------------------------------
# # 1️⃣2️⃣ OPTIONAL: SAVE TRAINING PERFORMANCE PLOT
# # -------------------------------------------------
# import matplotlib.pyplot as plt

# plt.figure(figsize=(8, 4))
# plt.plot(history.history['accuracy'], label='Train Accuracy')
# plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
# plt.title('Model Accuracy')
# plt.xlabel('Epochs')
# plt.ylabel('Accuracy')
# plt.legend()
# plt.tight_layout()
# plt.savefig(os.path.join(MODELS_DIR, "training_accuracy_plot.png"))
# print("📈 Training accuracy plot saved!")
