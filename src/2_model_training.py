# # =========================
# # 2_model_training.py
# # =========================
# import pandas as pd
# import joblib
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
# from sklearn.metrics import accuracy_score

# # --- Load dataset ---
# data_path = "../respiratory_features.csv"
# data = pd.read_csv(data_path)
# print("✅ Data loaded successfully!")
# print(f"Shape: {data.shape}")
# print(f"Columns: {list(data.columns)}")

# # --- Drop non-numeric columns ---
# X = data.drop(columns=["label", "filename"], errors="ignore")
# y = data["label"]

# # --- Encode labels ---
# encoder = LabelEncoder()
# y_encoded = encoder.fit_transform(y)

# # --- Feature scaling ---
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# # --- Check class counts ---
# class_counts = pd.Series(y_encoded).value_counts()
# print("\n📊 Class distribution:")
# print(class_counts)

# # --- Safe stratified split ---
# if (class_counts < 2).any():
#     print("\n⚠️ Some classes have fewer than 2 samples. Using non-stratified split.")
#     stratify_option = None
# else:
#     stratify_option = y_encoded

# X_train, X_test, y_train, y_test = train_test_split(
#     X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=stratify_option
# )

# # --- Define models ---
# rf = RandomForestClassifier(n_estimators=100, random_state=42)
# gb = GradientBoostingClassifier(n_estimators=100, random_state=42)

# # --- Ensemble model ---
# ensemble = VotingClassifier(estimators=[('rf', rf), ('gb', gb)], voting='soft')
# ensemble.fit(X_train, y_train)

# # --- Evaluate ---
# y_pred = ensemble.predict(X_test)
# acc = accuracy_score(y_test, y_pred)
# print(f"\n✅ Model trained successfully! Accuracy: {acc:.2f}")

# # --- Save models and encoders ---
# joblib.dump(ensemble, "../models/ensemble_model.pkl")
# joblib.dump(encoder, "../models/label_encoder.pkl")
# joblib.dump(scaler, "../models/scaler.pkl")

# print("\n📦 Models saved successfully in '../models/'")















# # ============================================================
# # 2_model_training.py — Train ML Models for Respiratory Disease Detection
# # ============================================================

# import pandas as pd
# import numpy as np
# import joblib
# import warnings
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
# from xgboost import XGBClassifier
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# warnings.filterwarnings("ignore")

# print("🔹 Loading feature dataset...")

# # ============================================================
# #  STEP 1: Load Feature Data
# # ============================================================
# data_path = "../respiratory_features.csv"

# try:
#     data = pd.read_csv(data_path)
#     print(f"✅ Data loaded successfully! Shape: {data.shape}")
# except FileNotFoundError:
#     print("❌ ERROR: features.csv not found in '../data/' folder!")
#     exit()

# # ============================================================
# #  STEP 2: Preprocessing (Remove non-numeric columns, Encode labels, Scale features)
# # ============================================================
# non_numeric_cols = [col for col in data.columns if data[col].dtype == 'object' and col != 'label']
# X = data.drop(columns=["label"] + non_numeric_cols, errors='ignore')
# y = data["label"]

# print(f"🧾 Dropped non-numeric columns: {non_numeric_cols}")

# # Encode target labels
# label_encoder = LabelEncoder()
# y_encoded = label_encoder.fit_transform(y)

# # Save encoder for later use in prediction/app
# joblib.dump(label_encoder, "../models/label_encoder.pkl")

# # Scale numeric features
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)
# joblib.dump(scaler, "../models/scaler.pkl")
# print("✅ Feature scaling completed and saved!")

# # ============================================================
# #  STEP 3: Split Data into Train/Test Sets
# # ============================================================
# # ============================================================
# #  STEP 3: Split Data into Train/Test Sets (Handle small classes)
# # ============================================================
# try:
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
#     )
#     print(f"✅ Stratified dataset split into Train ({len(X_train)}) and Test ({len(X_test)}) samples")
# except ValueError:
#     print("⚠️ Some classes have too few samples — using random split instead.")
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_scaled, y_encoded, test_size=0.2, random_state=42
#     )
#     print(f"✅ Random dataset split into Train ({len(X_train)}) and Test ({len(X_test)}) samples")

# # ============================================================
# #  STEP 4: Model Training
# # ============================================================

# # Random Forest Model
# rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
# rf_model.fit(X_train, y_train)
# print("🌲 Random Forest trained successfully!")

# # XGBoost Model
# xgb_model = XGBClassifier(
#     n_estimators=200,
#     learning_rate=0.05,
#     max_depth=5,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     random_state=42
# )
# xgb_model.fit(X_train, y_train)
# print("⚡ XGBoost model trained successfully!")

# # Gradient Boosting (optional, adds more diversity)
# gb_model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42)
# gb_model.fit(X_train, y_train)
# print("🌿 Gradient Boosting trained successfully!")

# # Ensemble Voting Classifier (combine all 3 models)
# ensemble = VotingClassifier(
#     estimators=[('rf', rf_model), ('xgb', xgb_model), ('gb', gb_model)],
#     voting='soft'
# )
# ensemble.fit(X_train, y_train)
# print("🤝 Ensemble (RF + XGB + GB) trained successfully!")

# # ============================================================
# #  STEP 5: Evaluation
# # ============================================================
# y_pred = ensemble.predict(X_test)
# acc = accuracy_score(y_test, y_pred)
# print("\n✅ Model Evaluation Results:")
# print(f"🎯 Accuracy: {acc:.2f}")
# print("\n📊 Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))
# print("\n📉 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# # ============================================================
# #  STEP 6: Save Models
# # ============================================================
# joblib.dump(rf_model, "../models/random_forest_model.pkl")
# joblib.dump(xgb_model, "../models/xgboost_model.pkl")
# joblib.dump(ensemble, "../models/ensemble_model.pkl")

# print("\n💾 All models saved successfully in '../models/' folder!")
# print("🎉 Training pipeline completed successfully!")












# import pandas as pd
# import numpy as np
# import joblib
# import warnings
# from collections import Counter
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
# from xgboost import XGBClassifier
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from imblearn.over_sampling import SMOTE  # for handling imbalance

# warnings.filterwarnings("ignore")

# print("🔹 Loading feature dataset...")

# # ============================================================
# # STEP 1: Load Feature Data
# # ============================================================
# data_path = "../respiratory_features.csv"  # path to your features file

# try:
#     df = pd.read_csv(data_path)
#     print(f"✅ Data loaded successfully! Shape: {df.shape}")
# except FileNotFoundError:
#     print("❌ ERROR: respiratory_features.csv not found!")
#     exit()

# # ============================================================
# # STEP 2: Identify Label Column
# # ============================================================
# if 'label' in df.columns:
#     y = df['label']
#     X = df.drop(columns=['label'])
# elif 'Diagnosis' in df.columns:
#     y = df['Diagnosis']
#     X = df.drop(columns=['Diagnosis'])
# elif 'disease' in df.columns:
#     y = df['disease']
#     X = df.drop(columns=['disease'])
# else:
#     raise KeyError("❌ Could not find label column! Please check your CSV columns.")

# print(f"✅ Using '{y.name}' as the target label.")

# # Drop other non-numeric columns like filenames
# non_numeric_cols = [col for col in X.columns if X[col].dtype == 'object']
# if non_numeric_cols:
#     X = X.drop(columns=non_numeric_cols)
#     print(f"🧾 Dropped non-numeric columns: {non_numeric_cols}")

# # ============================================================
# # STEP 3: Encode and Scale
# # ============================================================
# label_encoder = LabelEncoder()
# y_encoded = label_encoder.fit_transform(y)
# joblib.dump(label_encoder, "../models/label_encoder.pkl")

# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)
# joblib.dump(scaler, "../models/scaler.pkl")
# print("✅ Feature scaling and encoding completed!")

# # ============================================================
# # STEP 4: Train-Test Split
# # ============================================================
# try:
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
#     )
#     print(f"✅ Stratified dataset split: Train = {len(X_train)}, Test = {len(X_test)}")
# except ValueError:
#     print("⚠️ Some classes have too few samples — using random split instead.")
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_scaled, y_encoded, test_size=0.2, random_state=42
#     )
#     print(f"✅ Random dataset split: Train = {len(X_train)}, Test = {len(X_test)}")

# # ============================================================
# # STEP 5: Handle Class Imbalance with SMOTE (Safe Mode)
# # ============================================================
# print("\n⚖️ Applying SMOTE oversampling to balance classes...")
# print("📊 Class distribution before SMOTE:", Counter(y_train))

# # Remove extremely rare classes (less than 2 samples)
# class_counts = Counter(y_train)
# rare_classes = [cls for cls, count in class_counts.items() if count < 2]

# if rare_classes:
#     print(f"⚠️ Removing rare classes with <2 samples: {rare_classes}")
#     keep_indices = [i for i, label in enumerate(y_train) if label not in rare_classes]
#     X_train = X_train[keep_indices]
#     y_train = y_train[keep_indices]

# # Recalculate k_neighbors safely
# class_counts = Counter(y_train)
# min_class_count = min(class_counts.values())
# k_neighbors = min(3, max(1, min_class_count - 1))

# if min_class_count < 2:
#     print("⚠️ Still too few samples for SMOTE — skipping oversampling.")
#     X_train_res, y_train_res = X_train, y_train
# else:
#     smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
#     X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
#     print("✅ SMOTE applied successfully! New class distribution:", Counter(y_train_res))

# # ============================================================
# # STEP 5.1: Remap labels to start from 0 (Fix for XGBoost)
# # ============================================================
# unique_labels = sorted(list(set(y_train_res)))
# label_mapping = {old: new for new, old in enumerate(unique_labels)}
# y_train_res = np.array([label_mapping[y] for y in y_train_res])
# y_test = np.array([label_mapping.get(y, -1) for y in y_test if y in label_mapping])

# print(f"✅ Label classes remapped to start from 0: {label_mapping}")

# # ============================================================
# # STEP 6: Train Models
# # ============================================================
# print("\n🚀 Training models...")

# rf_model = RandomForestClassifier(n_estimators=300, random_state=42)
# rf_model.fit(X_train_res, y_train_res)
# print("🌲 Random Forest trained successfully!")

# xgb_model = XGBClassifier(
#     n_estimators=300,
#     learning_rate=0.05,
#     max_depth=6,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     random_state=42,
#     num_class=len(np.unique(y_train_res))
# )
# xgb_model.fit(X_train_res, y_train_res)
# print("⚡ XGBoost trained successfully!")

# gb_model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42)
# gb_model.fit(X_train_res, y_train_res)
# print("🌿 Gradient Boosting trained successfully!")

# ensemble = VotingClassifier(
#     estimators=[('rf', rf_model), ('xgb', xgb_model), ('gb', gb_model)],
#     voting='soft'
# )
# ensemble.fit(X_train_res, y_train_res)
# print("🤝 Ensemble (RF + XGB + GB) trained successfully!")

# # ============================================================
# # STEP 7: Evaluate Models
# # ============================================================
# print("\n📊 Evaluating model on test set...")
# y_pred = ensemble.predict(X_test)
# acc = accuracy_score(y_test, y_pred)

# print("\n✅ Model Evaluation Results:")
# print(f"🎯 Accuracy: {acc:.2f}\n")
# print("📋 Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))
# print("\n📉 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# # ============================================================
# # STEP 8: Save Models
# # ============================================================
# joblib.dump(rf_model, "../models/random_forest_model.pkl")
# joblib.dump(xgb_model, "../models/xgboost_model.pkl")
# joblib.dump(gb_model, "../models/gradient_boost_model.pkl")
# joblib.dump(ensemble, "../models/ensemble_model.pkl")

# print("\n💾 All models saved successfully in '../models/' folder!")
# print("🎉 Training pipeline completed successfully!")














# ============================================================
# Respiratory Disease Detection - Model Training Script
# ============================================================

import pandas as pd
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier
import joblib
import warnings

warnings.filterwarnings('ignore')

# ============================================================
# 1️⃣ Load Dataset
# ============================================================
print("🔹 Loading feature dataset...")
data = pd.read_csv('../respiratory_features.csv')

print(f"✅ Data loaded successfully! Shape: {data.shape}")

# Drop non-numeric columns (like filename)
if 'filename' in data.columns:
    data = data.drop(columns=['filename'])
    print("🧾 Dropped non-numeric columns: ['filename']")

# ============================================================
# 2️⃣ Prepare Data
# ============================================================
target_col = 'label'
if target_col not in data.columns:
    raise ValueError(f"❌ Target column '{target_col}' not found in dataset!")

X = data.drop(columns=[target_col])
y = data[target_col]

print("✅ Using 'label' as the target label.")

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✅ Feature scaling completed!")

# Save the scaler for later use
joblib.dump(scaler, '../models/scaler.pkl')

# ============================================================
# 3️⃣ Train-Test Split
# ============================================================
# Try stratified split, fallback to random if it fails
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )
except ValueError:
    print("⚠️ Some classes too small for stratified split — using random split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

# ============================================================
# 4️⃣ Handle Class Imbalance
# ============================================================
print("\n⚖️ Applying SMOTETomek (hybrid resampling)...")
print("📊 Class distribution before balancing:", Counter(y_train))

# Remove rare classes (<2 samples)
rare_classes = [cls for cls, count in Counter(y_train).items() if count < 2]
if rare_classes:
    print(f"⚠️ Removing rare classes with <2 samples: {rare_classes}")
    mask = ~y_train.isin(rare_classes)
    X_train = X_train[mask]
    y_train = y_train[mask]

# Apply SMOTETomek
try:
    smote = SMOTETomek(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print("✅ SMOTETomek applied successfully! New class distribution:", Counter(y_train_res))

except ValueError as e:
    print(f"⚠️ SMOTETomek failed due to small classes: {e}")
    print("🔁 Falling back to RandomOverSampler (simple oversampling)...")
    ros = RandomOverSampler(random_state=42)
    X_train_res, y_train_res = ros.fit_resample(X_train, y_train)
    print("✅ RandomOverSampler applied successfully! New class distribution:", Counter(y_train_res))

# Encode labels to start from 0
le = LabelEncoder()
y_train_res = le.fit_transform(y_train_res)
y_test = le.transform(y_test)

# Save label encoder
joblib.dump(le, '../models/label_encoder.pkl')
print("✅ Label classes encoded and saved.")

# ============================================================
# 5️⃣ Model Training
# ============================================================
print("\n🚀 Training models...")

rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train_res, y_train_res)
print("🌲 Random Forest trained successfully!")

xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
xgb_model.fit(X_train_res, y_train_res)
print("⚡ XGBoost trained successfully!")

gb_model = GradientBoostingClassifier(n_estimators=200, random_state=42)
gb_model.fit(X_train_res, y_train_res)
print("🌿 Gradient Boosting trained successfully!")

# Ensemble (Voting Classifier)
ensemble = VotingClassifier(
    estimators=[('rf', rf_model), ('xgb', xgb_model), ('gb', gb_model)],
    voting='soft'
)
ensemble.fit(X_train_res, y_train_res)
print("🤝 Ensemble (RF + XGB + GB) trained successfully!")

# ============================================================
# 6️⃣ Evaluation
# ============================================================
print("\n📊 Evaluating model on test set...")

y_pred = ensemble.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("\n✅ Model Evaluation Results:")
print(f"🎯 Accuracy: {acc:.2f}\n")

print("📋 Classification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("\n📉 Confusion Matrix:\n", cm)

# ============================================================
# 7️⃣ Save Models
# ============================================================
joblib.dump(rf_model, '../models/random_forest.pkl')
joblib.dump(xgb_model, '../models/xgboost.pkl')
joblib.dump(gb_model, '../models/gradient_boost.pkl')
joblib.dump(ensemble, '../models/ensemble_model.pkl')

print("\n💾 All models saved successfully in '../models/' folder!")
print("🎉 Training pipeline completed successfully!")
