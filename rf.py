import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    roc_auc_score
)
from imblearn.over_sampling import SMOTE
from preprocessingnew import preprocess_data
from sklearn.impute import SimpleImputer

# Load datasets
kyc_df = pd.read_csv("KYC_Data.csv")
txn_df = pd.read_csv("Transaction_Data.csv")

# Merge KYC + Transactions
df = txn_df.merge(
    kyc_df,
    on="IC Number",
    how="left"
)

# Define target
TARGET = "is_fraud"

y = df[TARGET]
X_raw = df.drop(columns=[TARGET])

# debugging
print("\n--- RAW Income Range ---")
print(df["Income Range"])

# Preprocess (TRAINING)
X = preprocess_data(X_raw, is_training=True)

# debugging
print("\n--- Transformed Income Columns ---")
print(X[["income_min", "income_max", "income_mid"]])

# Save feature schema
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Handle NaN before SMOTE
imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_test.columns
)

# Save imputer
joblib.dump(imputer, "imputer.pkl")

# Train model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluation
#y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob > 0.3).astype(int)

# Results Output
print("\nRandom Forest Model Performance:")
print("\n-----------------------")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred, zero_division=0))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "fraud_model.pkl")

# debugging
#print(X.columns.tolist())

feature_importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print(feature_importance.head(20))

print("\nModel saved as fraud_model.pkl")
print("Feature columns saved as feature_columns.pkl")
print("Imputers saved as imputer.pkl")
