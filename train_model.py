# train_model.py

import pandas as pd
import numpy as np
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
from preprocessing import preprocess_data, compute_velocity_features
from sklearn.impute import SimpleImputer

# 1. Load & Merge
# Load customer KYC data and transaction data.
kyc_df = pd.read_csv("KYC_Data.csv")
txn_df = pd.read_csv("Transaction_Data5k.csv")

# Merge transaction records with customer profile data using IC Number.
# This allows the model to use both transaction-level and customer-level features.
df = txn_df.merge(
    kyc_df,
    on="IC Number",
    how="left"
)

# 2. Parse Date & Amount
# Convert transaction timestamp into datetime format for time-based feature engineering.
df["Date & Time"] = pd.to_datetime(
    df["Date & Time"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

# Clean transaction amount by removing currency symbols and commas, then convert it into a numeric value.
df["Amount (MYR)"] = (
    df["Amount (MYR)"]
    .astype(str)
    .str.replace("RM", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# 3. Feature engineering: Velocity and Behavioral features
df = compute_velocity_features(df)

# 4. Define target variable and preprocess features
TARGET = "is_fraud"

# Separate target label from input features.
y = df[TARGET]
X_raw = df.drop(columns=[TARGET])

X = preprocess_data(X_raw, is_training=True)

print(f"\nTotal features after preprocessing : {X.shape[1]}")
print(f"Total samples                      : {X.shape[0]}")
print(f"Fraud rate                         : {y.mean():.2%}")

# 5. Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# 6. Impute - Handle NaNs (first imputer - all features, for MDI model only)
# Temporary imputer for feature selection.
# It is not saved because it is not used during prediction.
imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns
)
y_train = y_train.reset_index(drop=True)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_test.columns
)
y_test = y_test.reset_index(drop=True)

# 7. Train Model for MDI Feature Importance
print("\n--- Training model for feature importance ---")
# This model is trained on the full feature space to estimate feature importance.
# The importance scores are later used to select the top features.
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# 8. Feature Selection - MDI Importance + TOP-N CUTOFF
print("\n--- Selecting top features ---")
# Extract feature importance values from the temporary Random Forest model.
# MDI means Mean Decrease in Impurity, which measures how much each feature contributes to reducing classification uncertainty across the trees.
importance_df = pd.DataFrame({
    "Feature"   : X_train.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False).reset_index(drop=True)

print("\nTop 30 features by MDI importance:")
print(importance_df.head(30).to_string(index=False))

# Keep only the top 100 most important features.
# This reduces the high-dimensional one-hot encoded feature space.
TOP_N = 100
top_features = importance_df.head(TOP_N)["Feature"].tolist()

X_train_stage1 = X_train[top_features]
X_test_stage1  = X_test[top_features]

print(f"\nKept top {TOP_N} features (dropped {X_train.shape[1] - TOP_N} "
      f"low-importance columns)")

# 9. Feature Selection - Correlation Pruning
print("\n--- Correlation pruning ---")
# Highly correlated features may provide duplicated information.
# Correlation pruning removes one feature from each highly correlated pair.
CORRELATION_THRESHOLD = 0.85

corr_matrix    = X_train_stage1.corr().abs()
# Keep only the upper triangle of the correlation matrix to avoid checking each feature pair twice.
upper_triangle = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

correlated_to_drop = []

for col in upper_triangle.columns:
    partners = upper_triangle.index[
        upper_triangle[col] > CORRELATION_THRESHOLD
    ].tolist()

    for partner in partners:
        # Skip feature pairs where either feature has already been marked for removal.
        if col in correlated_to_drop or partner in correlated_to_drop:
            continue
        
        # Compare MDI importance scores and drop the less important feature.
        imp_col     = importance_df.loc[importance_df["Feature"] == col,     "Importance"].values[0]
        imp_partner = importance_df.loc[importance_df["Feature"] == partner, "Importance"].values[0]

        # Drop the less important feature and keep the stronger one.
        drop = col if imp_col < imp_partner else partner
        keep = partner if drop == col else col
        correlated_to_drop.append(drop)

        print(f"  '{col}' <-> '{partner}'")
        print(f"    keep '{keep}' ({max(imp_col, imp_partner):.6f}), "
              f"drop '{drop}' ({min(imp_col, imp_partner):.6f})")

if not correlated_to_drop:
    print("  No highly correlated pairs found — nothing pruned.")

# Remove redundant correlated features from both training and testing sets.
X_train_final = X_train_stage1.drop(columns=correlated_to_drop, errors="ignore")
X_test_final  = X_test_stage1.drop(columns=correlated_to_drop, errors="ignore")

# Save the final selected feature names.
final_feature_columns = X_train_final.columns.tolist()

print(f"\nFinal feature count : {len(final_feature_columns)} "
      f"(started with {X_train.shape[1]})")

# 10. Final imputation for selected features
# This second imputer is fitted only on the final selected features.
# It is saved and reused in predict.py to ensure prediction data is imputed in the same way as the final model training data.
imputer_final = SimpleImputer(strategy="median")

X_train_final = pd.DataFrame(
    imputer_final.fit_transform(X_train_final),
    columns=X_train_final.columns
)
X_test_final = pd.DataFrame(
    imputer_final.transform(X_test_final),
    columns=X_test_final.columns
)
# Save only the final deployment imputer.
joblib.dump(imputer_final, "imputer.pkl")

# 11. Retrain Final Model on Selected Features
print("\n--- Retraining on selected features ---")
# Train the final Random Forest model using only the selected feature set.
model_final = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
model_final.fit(X_train_final, y_train)

# Predict fraud probabilities on the test set.
y_prob_final = model_final.predict_proba(X_test_final)[:, 1]

# 12. Threshold tuning for ML-only model evaluation
# Search for the probability threshold that gives the best F1 score.
# Note: This tunes the ML-only decision threshold, not the hybrid ML + rule threshold.
thresholds = np.arange(0.01, 0.99, 0.01)
best_f1, best_thresh = 0, 0.5

for t in thresholds:
    preds = (y_prob_final > t).astype(int)
    score = f1_score(y_test, preds, zero_division=0)
    if score > best_f1:
        best_f1    = score
        best_thresh = t

print(f"\nBest threshold : {best_thresh:.2f}")
print(f"Best F1        : {best_f1:.4f}")

# Use the best threshold found above for ML-only model evaluation.
THRESHOLD = best_thresh # Using Best Threshold Found Above: 0.47.

y_pred_final = (y_prob_final > THRESHOLD).astype(int)

# 13. Evaluate final ML model
print("\nRandom Forest Model Performance:")
print("-" * 40)
print(f"Accuracy  : {accuracy_score(y_test, y_pred_final):.4f}")
print(f"Precision : {precision_score(y_test, y_pred_final, zero_division=0):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred_final, zero_division=0):.4f}")
print(f"F1 Score  : {f1_score(y_test, y_pred_final, zero_division=0):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob_final):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_final))

# 14. Save final model artifacts
# Save the final trained model, selected feature list, and final imputer.
# These files are loaded by predict.py during fraud scoring.
joblib.dump(model_final,           "fraud_model.pkl")
joblib.dump(final_feature_columns, "feature_columns.pkl")
# imputer_final already saved in step 10.

print("\nSaved:")
print("  fraud_model.pkl      — retrained model on selected features")
print("  feature_columns.pkl  — selected feature list")
print("  imputer.pkl          — refit on selected features only")