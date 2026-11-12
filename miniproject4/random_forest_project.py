"""
Random Forest Machine Learning Project
Problem  : Predict whether a telecom customer will churn (Classification)
Dataset  : Telco Customer Churn (real-world data, ~7,043 rows)
Source   : Kaggle - https://www.kaggle.com/datasets/blastchar/telco-customer-churn
File     : WA_Fn-UseC_-Telco-Customer-Churn.csv  (place it next to this script)
"""

# 1. Import required libraries
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # works without a display; plots are saved as images
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

# 2. Load the dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 3. Basic data exploration
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nInfo:")
df.info()
print("\nTarget distribution:\n", df["Churn"].value_counts())

# 4. Handle missing values
# TotalCharges is stored as text; blank strings are really missing values.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\nMissing values before cleaning:\n", df.isnull().sum()[df.isnull().sum() > 0])
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df = df.drop(columns=["customerID"])  # ID has no predictive meaning
print("Missing values after cleaning:", df.isnull().sum().sum())

# 5. Encode categorical variables
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})   # target -> 0/1
df = pd.get_dummies(df, drop_first=True)              # one-hot encode the rest

# 6. Split features (X) and target (y)
X = df.drop(columns=["Churn"])
y = df["Churn"]

# 7. Train-test split (stratified keeps the churn ratio equal in both sets)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("\nTrain size:", X_train.shape, "Test size:", X_test.shape)

# 8 & 9. Apply the Random Forest model and train it
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# 10. Make predictions
y_pred = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]

# 11. Evaluate the model
print("\n===== Evaluation (baseline Random Forest) =====")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall   :", round(recall_score(y_test, y_pred), 4))
print("F1-score :", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_proba), 4))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", bbox_inches="tight")
plt.close()

# Bonus: Cross-validation
cv_scores = cross_val_score(rf, X, y, cv=5, scoring="accuracy")
print("\n5-fold CV accuracy:", cv_scores.round(4), "| Mean:", round(cv_scores.mean(), 4))

# Bonus: Hyperparameter tuning (small grid so it runs quickly)
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 3, 5],
}
grid = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1),
                    param_grid, cv=3, scoring="f1", n_jobs=-1)
grid.fit(X_train, y_train)
print("\nBest parameters:", grid.best_params_)
best_rf = grid.best_estimator_
y_pred_best = best_rf.predict(X_test)

print("\n===== Evaluation (tuned Random Forest) =====")
print("Accuracy :", round(accuracy_score(y_test, y_pred_best), 4))
print("Precision:", round(precision_score(y_test, y_pred_best), 4))
print("Recall   :", round(recall_score(y_test, y_pred_best), 4))
print("F1-score :", round(f1_score(y_test, y_pred_best), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test, best_rf.predict_proba(X_test)[:, 1]), 4))

# 12. Feature importance (from the tuned model)
importances = pd.Series(best_rf.feature_importances_, index=X.columns)
top10 = importances.sort_values(ascending=False).head(10)
print("\nTop 10 important features:\n", top10)

plt.figure(figsize=(8, 5))
top10.sort_values().plot(kind="barh", color="steelblue")
plt.title("Top 10 Feature Importances - Random Forest")
plt.xlabel("Importance")
plt.savefig("feature_importance.png", bbox_inches="tight")
plt.close()

# Bonus: Save the model
joblib.dump(best_rf, "random_forest_churn_model.pkl")
print("\nModel saved as random_forest_churn_model.pkl")

# 13. Conclusion
# Write it in your report using YOUR printed numbers: how well the model did,
# which features mattered most (e.g. contract type, tenure, charges), and
# what the business could do with that (target month-to-month customers).
