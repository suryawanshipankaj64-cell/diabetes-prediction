# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ----------------------------
# Streamlit Configuration
# ----------------------------
st.set_page_config(page_title="Diabetes Prediction", layout="centered")
st.title("🩺 Diabetes Prediction System")

# ----------------------------
# Path to Dataset
# ----------------------------
CSV_PATH = r"C:\Users\surya\OneDrive\Desktop\ml\diabetes_clean.csv"  # update if needed

# ----------------------------
# Load & Train Model
# ----------------------------
@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_data
def train_model(df):
    # Drop 'Pregnancies' if exists (for compatibility)
    if "Pregnancies" in df.columns:
        df = df.drop("Pregnancies", axis=1)
    
    feature_cols = [c for c in df.columns if c != "Outcome"]
    X = df[feature_cols]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=5, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=5)
    model.fit(X_train, y_train)
    return model, feature_cols, df

# Load data and train
try:
    df = load_data(CSV_PATH)
except FileNotFoundError:
    st.error(f"CSV file not found at: {CSV_PATH}")
    st.stop()

model, feature_cols, df = train_model(df)

# ----------------------------
# Input Section
# ----------------------------
st.subheader("Enter Patient Data")

medians = df[feature_cols].median().to_dict()
user_vals = []
cols = st.columns(2)

for i, feat in enumerate(feature_cols):
    default = medians.get(feat, 0)
    if feat.lower() == "age":
        val = cols[i % 2].number_input(
            feat, min_value=0, max_value=120, value=int(default), step=1, key=feat
        )
    elif feat.lower() == "bmi":
        val = cols[i % 2].number_input(
            feat, min_value=0.0, max_value=70.0, value=float(default), step=0.1, key=feat
        )
    elif "pedigree" in feat.lower():
        val = cols[i % 2].number_input(
            feat, min_value=0.0, max_value=5.0, value=float(default), step=0.01, key=feat
        )
    else:
        val = cols[i % 2].number_input(
            feat, min_value=0.0, max_value=1000.0, value=float(default), step=1.0, key=feat
        )
    user_vals.append(val)

# ----------------------------
# Prediction Section
# ----------------------------
if st.button("Predict"):
    sample = np.array([user_vals])
    pred = model.predict(sample)[0]
    prob = model.predict_proba(sample)[0][1]

    st.write("---")
    if pred == 1:
        st.error(f"🩸 Result: Patient is **Diabetic (HIGH RISK)**")
        st.write(f"🔹 Probability of Diabetes: **{prob*100:.2f}%**")
    else:
        st.success(f"💚 Result: Patient is **NOT Diabetic (LOW RISK)**")
        st.write(f"🔹 Probability of Diabetes: **{prob*100:.2f}%**")

# ----------------------------
# Footer (Feature Info)
# ----------------------------
st.caption(f"Model trained with features: {feature_cols}")
