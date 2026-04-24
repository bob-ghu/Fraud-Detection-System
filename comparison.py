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
kyc_df = pd.read_csv("KYC_Data.csv")
txn_df = pd.read_csv("Transaction_Data5k.csv")

df = txn_df.merge(kyc_df, on="IC Number", how="left")

# 2. Parse Date & Amount
df["Date & Time"] = pd.to_datetime(
    df["Date & Time"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

df["Amount (MYR)"] = (
    df["Amount (MYR)"]
    .astype(str)
    .str.replace("RM", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# 3. Velocity and Behavioral Features
df = compute_velocity_features(df)

# 4. Define Target & Preprocess
TARGET = "is_fraud"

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

# 6. Impute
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

joblib.dump(imputer, "imputer.pkl")

# 7. Train baseline model (all features)
print("\n" + "=" * 60)
print("STEP 1 — Baseline model (all features)")
print("=" * 60)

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

y_prob_base = model.predict_proba(X_test)[:, 1]

THRESHOLD = 0.47
y_pred_base = (y_prob_base > THRESHOLD).astype(int)

print(f"\nBaseline Performance (threshold = {THRESHOLD}):")
print("-" * 40)
print(f"Accuracy  : {accuracy_score(y_test, y_pred_base):.4f}")
print(f"Precision : {precision_score(y_test, y_pred_base, zero_division=0):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred_base, zero_division=0):.4f}")
print(f"F1 Score  : {f1_score(y_test, y_pred_base, zero_division=0):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob_base):.4f}")
print(classification_report(y_test, y_pred_base))

# 8. Feature Selection — MDI Importance + TOP-N CUTOFF
print("=" * 60)
print("STEP 2 — Feature selection: MDI importance + top-N cutoff")
print("=" * 60)

# Build importance table
importance_df = pd.DataFrame({
    "Feature"   : X_train.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False).reset_index(drop=True)

print("\nTop 30 features by MDI importance:")
print(importance_df.head(30).to_string(index=False))

# Stage 1: Keep top N features
TOP_N = 100

top_features = importance_df.head(TOP_N)["Feature"].tolist()

X_train_stage1 = X_train[top_features]
X_test_stage1  = X_test[top_features]

print(f"\nKept top {TOP_N} features (dropped {X_train.shape[1] - TOP_N} "
      f"low-importance columns)")

# Stage 2: Correlation pruning
print("\n" + "=" * 60)
print("STEP 3 — Correlation pruning (r > 0.85 pairs)")
print("=" * 60)

CORRELATION_THRESHOLD = 0.85

corr_matrix    = X_train_stage1.corr().abs()
upper_triangle = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

correlated_to_drop = []

for col in upper_triangle.columns:
    partners = upper_triangle.index[
        upper_triangle[col] > CORRELATION_THRESHOLD
    ].tolist()

    for partner in partners:
        if col in correlated_to_drop or partner in correlated_to_drop:
            continue

        imp_col     = importance_df.loc[importance_df["Feature"] == col,     "Importance"].values[0]
        imp_partner = importance_df.loc[importance_df["Feature"] == partner, "Importance"].values[0]

        drop = col if imp_col < imp_partner else partner
        keep = partner if drop == col else col
        correlated_to_drop.append(drop)

        print(f"  '{col}' <-> '{partner}'")
        print(f"    keep '{keep}' ({max(imp_col,imp_partner):.6f}), "
              f"drop '{drop}' ({min(imp_col,imp_partner):.6f})")

if not correlated_to_drop:
    print("  No highly correlated pairs found — nothing pruned.")

X_train_final = X_train_stage1.drop(columns=correlated_to_drop, errors="ignore")
X_test_final  = X_test_stage1.drop(columns=correlated_to_drop, errors="ignore")

final_feature_columns = X_train_final.columns.tolist()

imputer_final = SimpleImputer(strategy="median")

X_train_final = pd.DataFrame(
    imputer_final.fit_transform(X_train_final),
    columns=X_train_final.columns
)
X_test_final = pd.DataFrame(
    imputer_final.transform(X_test_final),
    columns=X_test_final.columns
)

joblib.dump(imputer_final, "imputer.pkl")

print(f"\nFinal feature count : {len(final_feature_columns)}  "
      f"(started with {X_train.shape[1]})")

# 9. RETRAIN ON SELECTED FEATURES Retrain on Selected Features
print("\n" + "=" * 60)
print("STEP 4 — Retraining on selected features")
print("=" * 60)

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

y_prob_final = model_final.predict_proba(X_test_final)[:, 1]
y_pred_final = (y_prob_final > THRESHOLD).astype(int)

print(f"\nSelected Model Performance (threshold = {THRESHOLD}):")
print("-" * 40)
print(f"Accuracy  : {accuracy_score(y_test, y_pred_final):.4f}")
print(f"Precision : {precision_score(y_test, y_pred_final, zero_division=0):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred_final, zero_division=0):.4f}")
print(f"F1 Score  : {f1_score(y_test, y_pred_final, zero_division=0):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob_final):.4f}")
print(classification_report(y_test, y_pred_final))

# 10. Baseline vs Selected Comparison
print("=" * 60)
print("SUMMARY — Baseline vs Selected")
print("=" * 60)
print(f"{'Metric':<12} {'Baseline':>10} {'Selected':>10} {'Delta':>10}")
print("-" * 44)

metric_fns = {
    "Accuracy" : accuracy_score,
    "Precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
    "Recall"   : lambda yt, yp: recall_score(yt, yp, zero_division=0),
    "F1"       : lambda yt, yp: f1_score(yt, yp, zero_division=0),
}

for name, fn in metric_fns.items():
    base = fn(y_test, y_pred_base)
    sel  = fn(y_test, y_pred_final)
    delta = sel - base
    sign  = "+" if delta >= 0 else ""
    print(f"{name:<12} {base:>10.4f} {sel:>10.4f} {sign}{delta:>9.4f}")

base_auc = roc_auc_score(y_test, y_prob_base)
sel_auc  = roc_auc_score(y_test, y_prob_final)
delta_auc = sel_auc - base_auc
sign = "+" if delta_auc >= 0 else ""
print(f"{'ROC-AUC':<12} {base_auc:>10.4f} {sel_auc:>10.4f} {sign}{delta_auc:>9.4f}")

print(f"\n{'Features':<12} {X_train.shape[1]:>10} {len(final_feature_columns):>10} "
      f"{len(final_feature_columns) - X_train.shape[1]:>+10}")

# 11. Threshold Search
print("\n" + "=" * 60)
print("STEP 5 — Finding best F1 threshold")
print("=" * 60)

thresholds = np.arange(0.01, 0.99, 0.01)
best_f1, best_thresh = 0, THRESHOLD

for t in thresholds:
    preds = (y_prob_final > t).astype(int)
    score = f1_score(y_test, preds, zero_division=0)
    if score > best_f1:
        best_f1    = score
        best_thresh = t

print(f"Best threshold : {best_thresh:.2f}")
print(f"Best F1        : {best_f1:.4f}")

# 12. Save Artifacts
joblib.dump(model_final,           "fraud_model.pkl")
joblib.dump(final_feature_columns, "feature_columns.pkl")

print("\nSaved:")
print("  fraud_model.pkl      — retrained on selected features")
print("  feature_columns.pkl  — selected feature list")
print("  imputer.pkl          — saved earlier")
