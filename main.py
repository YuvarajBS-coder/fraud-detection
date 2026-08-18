import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib


# ==============================
# 1. Load Dataset
# ==============================

data = pd.read_csv("creditcard.csv")

print("First 5 rows:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nTransaction classes:")
print(data["Class"].value_counts())

print("\nMissing values:")
print(data.isnull().sum().sum())


# ==============================
# 2. Separate Features and Target
# ==============================

X = data.drop("Class", axis=1)
y = data["Class"]


# ==============================
# 3. Scale Amount
# ==============================

scaler = StandardScaler()

X["Amount"] = scaler.fit_transform(
    X["Amount"].values.reshape(-1, 1)
)


# ==============================
# 4. Train-Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==============================
# 5. Train Model
# ==============================

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# ==============================
# 6. Prediction
# ==============================

y_pred = model.predict(X_test)


# ==============================
# 7. Accuracy
# ==============================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)


# ==============================
# 8. Classification Report
# ==============================

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ==============================
# 9. Confusion Matrix
# ==============================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Fraud", "Fraud"],
    yticklabels=["Not Fraud", "Fraud"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Fraud Detection - Confusion Matrix")

plt.show()


# ==============================
# 10. Save Model + Scaler
# ==============================

joblib.dump(model, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel saved successfully!")