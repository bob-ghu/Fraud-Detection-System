import pandas as pd
from datetime import timedelta

def get_customer_history(df, customer_id, current_time):
    """
    Get past transactions of a customer before current transaction time
    """
    history = df[
        (df["IC Number"] == customer_id) &
        (df["Date & Time"] < current_time)
    ].sort_values("Date & Time")

    return history

def rule_unusual_merchant(row, history):
    reasons = []

    previous_merchants = history["Merchant Category Code (MCC)"].unique()

    if row["Merchant Category Code (MCC)"] not in previous_merchants and len(previous_merchants) > 5:
        reasons.append("Unusual merchant category")

    return reasons

def rule_high_value(row, history):
    reasons = []

    avg_spend = history["Amount (MYR)"].mean()

    if pd.notna(avg_spend):
        if row["Amount (MYR)"] > max(500, avg_spend * 5):
            reasons.append("High-value transaction")

    return reasons

def rule_repeated_small(row, history):
    reasons = []

    window_start = row["Date & Time"] - timedelta(minutes=15)

    recent_small = history[
        (history["Date & Time"] >= window_start) &
        (history["Amount (MYR)"] < 10)
    ]

    if len(recent_small) >= 3:
        reasons.append("Repeated small transactions")

    return reasons

def rule_cross_location(row, history):
    reasons = []

    window_start = row["Date & Time"] - timedelta(minutes=30)

    recent_txns = history[
        history["Date & Time"] >= window_start
    ]

    if not recent_txns.empty:
        last_location = recent_txns.iloc[-1]["City"]

        if row["City"] != last_location:
            reasons.append("Rapid cross-location transaction")

    return reasons

def rule_income_mismatch(row):
    reasons = []

    income_max = row.get("income_max")
    amount = row.get("Amount (MYR)")

    if pd.notna(income_max) and pd.notna(amount):
        if income_max > 0 and amount > income_max * 1.2:
            reasons.append("Transaction exceeds expected income capacity")

    return reasons

def rule_student_high_spend(row):
    reasons = []

    if row.get("Employment Status") == "Student":
        if row.get("Amount (MYR)", 0) > 3000:
            reasons.append("High-value transaction for student profile")

    return reasons

def rule_unknown_income(row):
    reasons = []

    income_max = row.get("income_max")
    amount = row.get("Amount (MYR)")
    employment = row.get("Employment Status")

    if pd.isna(income_max) and pd.notna(amount) and employment == "Unemployed":
        if amount > 5000:
            reasons.append("High-value transaction with unknown income")

    return reasons

def rule_self_employed_high_value(row):
    reasons = []

    employment = row.get("Employment Status")
    amount = row.get("Amount (MYR)")
    income_max = row.get("income_max")

    if employment == "Self-Employed" and pd.notna(amount):
        # Allow up to RM 20,000 without flag
        if amount <= 20000:
            return reasons

        # Flag only if extremely abnormal
        if pd.notna(income_max) and income_max > 0:
            if amount > income_max * 2:
                reasons.append(
                    "Unusually high transaction for self-employed profile"
                )
        else:
            if amount > 50000:
                reasons.append(
                    "Very high transaction for self-employed profile"
                )

    return reasons

def apply_rule_engine(row, full_df):
    """
    Apply all rule-based fraud detection
    """
    reasons = []

    history = get_customer_history(
        full_df,
        row["IC Number"],
        row["Date & Time"]
    )

    # debugging
    if not history.empty:
        print(f"\nHistory found for IC {row['IC Number']}:")
        print(history)

    reasons += rule_unusual_merchant(row, history)
    reasons += rule_high_value(row, history)
    reasons += rule_repeated_small(row, history)
    reasons += rule_cross_location(row, history)
    reasons += rule_income_mismatch(row)
    reasons += rule_student_high_spend(row)
    reasons += rule_unknown_income(row)
    reasons += rule_self_employed_high_value(row)

    return reasons