# predict.py
# Fraud prediction with fraud score (probability)
# This script loads the trained ML model, applies the same preprocessing
#   pipeline used during training, runs the rule engine, and produces a final
#   hybrid fraud decision using both ML score and rule-based score.

import pandas as pd
import joblib

from preprocessing import preprocess_data, parse_income_range, compute_velocity_features
from rule_engine import apply_rule_engine

# 1. Load trained model artifacts
# Load the final trained Random Forest model.
model = joblib.load("fraud_model.pkl")
# Load the selected feature columns used during final model training.
# This ensures prediction data has the same feature structure as training data.
feature_columns = joblib.load("feature_columns.pkl")
# Load the final imputer fitted on the selected training features.
imputer = joblib.load("imputer.pkl")

print("Model and feature schema loaded successfully.")

# 2. Load incoming transaction and KYC data
# Load customer profile data and transaction data.
kyc_df = pd.read_csv("KYC_Data.csv")
txn_df = pd.read_csv("Transaction_Data5k.csv")

# Select transactions to predict.
# Currently, all transactions are selected.
txn_row = txn_df.iloc[:]

# 3. Merge transaction data with KYC data
# Merge transaction records with customer KYC information using IC Number.
# This gives each transaction access to customer profile fields such as income range and employment status.
df = txn_row.merge(
    kyc_df,
    on="IC Number",
    how="left"
)

# 4. Parse date/time and transaction amount
# Convert transaction timestamp into datetime format.
# This is required for velocity features and rule-based checks.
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

# 5. Parse income values for rule engine
# The rule engine needs numerical income values before preprocessing.
# Therefore, income range is parsed here before rule checks are applied.
income_parsed = df["Income Range"].apply(parse_income_range)
df["income_min"] = income_parsed.apply(lambda x: x[0])
df["income_max"] = income_parsed.apply(lambda x: x[1])
df["income_mid"] = income_parsed.apply(lambda x: x[2])

# 6. Compute velocity and behavioral features
# Reset the index before computing velocity features so that the original row
#   order can be restored after compute_velocity_features() sorts the dataframe
#   by customer and transaction time.
df = df.reset_index(drop=True)
original_order = df.index.tolist()

df = compute_velocity_features(df)

# Restore the original transaction order after feature calculation.
# This keeps the final results aligned with the original input transaction order.
df = df.loc[original_order].reset_index(drop=True)

# 7. Apply rule-based fraud detection
rule_results = []

# Apply all fraud rules to each transaction.
# Each transaction returns a list of triggered rule reasons.
for _, row in df.iterrows():
    rule_flags = apply_rule_engine(row, df)

    rule_results.append({
        "Transaction ID": row["Transaction ID"],
        "Rule Flags": rule_flags,
        "Rule Count": len(rule_flags)
    })

rule_df = pd.DataFrame(rule_results)

# 8. Preprocess data for ML prediction
# Apply the same preprocessing function used during training.
# During prediction, feature_columns ensures the final input columns match
# the selected feature set saved from train_model.py.
X = preprocess_data(
    df,
    feature_columns=feature_columns,
    is_training=False
)

# 9. Apply final imputer
# Apply the final imputer fitted on the selected training features.
# This handles missing values in the same way as during final model training.
X = pd.DataFrame(
    imputer.transform(X),
    columns=X.columns
)

# 10. Generate ML fraud probabilities
# Predict probability of fraud for each transaction.
# The second column [:, 1] represents the probability of class 1 = fraud.
ml_scores = model.predict_proba(X)[:, 1]

# 11. Hybrid decision logic
THRESHOLD = 0.6         # Final hybrid threshold used for the combined ML + rule score.
RULE_WEIGHT = 0.2       # Each triggered rule adds 0.2.
MAX_RULE_BOOST = 0.5    # Rule contribution is capped so that rules influence the decision without completely dominating the ML score.

results = []

for i in range(len(df)):
    txn_id = df.iloc[i]["Transaction ID"]
    rule_flags = rule_df.iloc[i]["Rule Flags"]
    rule_count = rule_df.iloc[i]["Rule Count"]
    ml_score = ml_scores[i]

    # Weighted rule score.
    # Convert the number of triggered rules into a weighted rule score.
    rule_score = min(rule_count * RULE_WEIGHT, MAX_RULE_BOOST)

    # Combine ML probability and rule-based risk score.
    # The final score is capped at 1.0 to keep it within probability-like range.
    final_score = min(ml_score + rule_score, 1.0)

    # Classify transaction based on final hybrid fraud score.
    decision = "FRAUD" if final_score >= THRESHOLD else "LEGIT"

    # Provide explainable reason for the decision.
    if rule_flags:
        reason = (
            f"ML score = {ml_score:.4f}; "
            f"Rules triggered ({rule_count}): " + "; ".join(rule_flags)
        )
    else:
        reason = f"ML score = {ml_score:.4f}; No rules triggered"

    results.append({
        "Transaction ID": txn_id,
        "ML Score": round(ml_score, 4),
        "Rule Score": round(rule_score, 4),
        "Fraud Score": round(final_score, 4),
        "Decision": decision,
        "Reason": reason
    })

# 12. Display final fraud detection results
results_df = pd.DataFrame(results)

pd.set_option("display.max_rows", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", None)
pd.set_option("display.max_columns", None)

print("\nFinal Fraud Detection Results")
print(results_df)