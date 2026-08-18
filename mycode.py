# mycode.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

CSV_PATH = r"C:\Users\surya\OneDrive\Desktop\ml\diabetes.csv"  # <-- use raw string or change to "diabetes.csv"

df = pd.read_csv(CSV_PATH)
print(df.head())
print(df.info())
print("Nulls:\n", df.isnull().sum())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=5, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=5)
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Accuracy: {acc*100:.2f}%")
print("Classification report:\n", classification_report(y_test, pred))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

plt.figure(figsize=(8,5))
plt.title("Feature importance")
plt.barh(X.columns, model.feature_importances_)
plt.show()

# Single sample (same order as CSV columns except Outcome):
sample = [[2, 120, 70, 20, 80, 27.5, 0.45, 32]]
print("Sample prediction:", model.predict(sample)[0], "Prob:", model.predict_proba(sample)[0][1])
