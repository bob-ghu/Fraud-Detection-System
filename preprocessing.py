# preprocessing.py

import pandas as pd
import re
import numpy as np

# Income Range Parser
def parse_income_range(val):
    """
    Converts KYC income range strings into (min, max, mid) numeric tuples.
 
    Handles two formats:
        "< MYR 2,000"        → (0.0, 2000.0, 1000.0)
        "MYR 5,001 - 8,000"  → (5001.0, 8000.0, 6500.5)
 
    Returns (nan, nan, nan) if the value is missing or unparseable.
    """
    if pd.isna(val):
        return np.nan, np.nan, np.nan

    val = str(val)

    # Normalize currency symbols and separators
    val = val.replace("MYR", "").replace("RM", "")
    val = val.replace(",", "")
    val = val.replace("–", "-")
    val = val.strip()

    # Case: < MYR 2000 - below a single threshold
    if "<" in val:
        max_val = float(re.findall(r"\d+", val)[0])
        return 0.0, max_val, max_val / 2

    # Case: range MYR 5001-8000 - a numeric range
    nums = re.findall(r"\d+", val)
    if len(nums) == 2:
        min_val = float(nums[0])
        max_val = float(nums[1])
        return min_val, max_val, (min_val + max_val) / 2

    # Return missing values if the income format cannot be parsed
    return np.nan, np.nan, np.nan

# Velocity and Behavioral Features
def compute_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes per-customer behavioral and velocity features in chronological order.
 
    IMPORTANT: Must be called AFTER parsing Date & Time (datetime) and
    Amount (MYR) (float), but BEFORE preprocess_data() - which drops both columns.
 
    All features use expanding windows with shift(1) so each row only sees
    transactions that came before it in time. This prevents data leakage where
    a transaction would "see" its own values or future transactions.
 
    Features added:
        hours_since_last_txn  : Time gap from previous transaction (NaN for first).
        cust_avg_amount       : Customer's average spend from all prior transactions.
        cust_std_amount       : Standard deviation of prior spend.
        amount_zscore_cust    : How many std deviations above/below the customer's mean.
        amount_vs_cust_avg    : Raw ratio of this transaction to the customer's average.
        txn_count_history     : Number of prior transactions for this customer.
        location_changed      : 1 if location differs from the previous transaction.
        new_mcc_flag          : 1 if this is the first time the customer uses this MCC.
    """

    # Sort transactions by customer and time to ensure previous transactions are correctly identified.
    df = df.sort_values(["IC Number", "Date & Time"]).copy()

    # Hours since last transaction
    # Calculate the time gap between the current and previous transaction.
    df["prev_txn_time"] = df.groupby("IC Number")["Date & Time"].shift(1)
    df["hours_since_last_txn"] = (
        df["Date & Time"] - df["prev_txn_time"]
    ).dt.total_seconds() / 3600

    df = df.drop(columns=["prev_txn_time"])

    # Customer's average and std spend
    df["cust_avg_amount"] = (
        df.groupby("IC Number")["Amount (MYR)"]
        .transform(lambda x: x.expanding().mean().shift(1))
    )
    # Calculate the customer's historical spending variation
    df["cust_std_amount"] = (
        df.groupby("IC Number")["Amount (MYR)"]
        .transform(lambda x: x.expanding().std().shift(1))
    )

    # Amount z-score vs customer's own history
    # Measure how unusual the transaction amount is compared to the customer's own historical spending pattern.
    df["amount_zscore_cust"] = (
        (df["Amount (MYR)"] - df["cust_avg_amount"])
        / (df["cust_std_amount"] + 1e-6)
    )

    # Ratio of this transaction to the customer's historical average
    # Calculate the ratio between the current transaction amount and the customer's historical average spending.
    # 1e-6 added to denominator to avoid division by zero.
    df["amount_vs_cust_avg"] = (
        df["Amount (MYR)"] / (df["cust_avg_amount"] + 1e-6)
    )

    # Number of transactions this customer has made so far (history depth)
    # Count how many previous transactions the customer has made. This helps indicate how much history is available for that customer.
    df["txn_count_history"] = (
        df.groupby("IC Number").cumcount()  # 0-indexed count of prior rows
    )

    # Location change flag
    # Detect whether the transaction location has changed compared to the customer's previous transaction.
    df["prev_location"] = df.groupby("IC Number")["Location"].shift(1)
    df["location_changed"] = (
        (df["Location"] != df["prev_location"]) & df["prev_location"].notna()
    ).astype(int)
    df = df.drop(columns=["prev_location"])

    # New MCC flag
    # Identify whether the merchant category is new for the customer. A value of 1 means the customer has not used this MCC before.
    def _new_mcc_flag(group):
        seen = set()
        flags = []
        for mcc in group:
            flags.append(1 if mcc not in seen else 0)
            seen.add(mcc)
        return flags

    mcc_col = df["Merchant Category Code (MCC)"].astype(str)
    df["new_mcc_flag"] = (
        df.assign(_mcc_str=mcc_col)
        .groupby("IC Number")["_mcc_str"]
        .transform(lambda x: _new_mcc_flag(x.tolist()))
    )

    # Drop helper columns
    df = df.drop(columns=["_mcc_str"], errors="ignore")

    return df

# Main Preprocessing Function
def preprocess_data(df: pd.DataFrame, feature_columns=None, is_training=False):
    """
    Shared preprocessing function used by both training (train_model.py) and prediction (predict.py).

    During training:
        - Cleans and transforms raw features
        - Creates engineered features
        - One-hot encodes categorical variables

    During prediction:
        - Applies the same preprocessing steps
        - Aligns the input features with the selected training feature columns
    """

    # Drop PII
    # Remove personally identifiable information and sensitive identifiers.
    # These fields should not be used directly by the ML model.
    df = df.drop(columns=[
        "Name",
        "Cardholder Name",
        "Card Number",
        "IC Number",
        "Phone Number",
        "Street Address"
    ], errors="ignore")

    # Datetime features
    # Extract time-based features from transaction timestamp.
    if "Date & Time" in df.columns:
        df["Date & Time"] = pd.to_datetime(
            df["Date & Time"],
            format="%d/%m/%Y %H:%M",
            errors="coerce"
        )
        df["txn_hour"] = df["Date & Time"].dt.hour
        df["txn_dayofweek"] = df["Date & Time"].dt.dayofweek
        # Drop original datetime column after extracting useful features.
        df = df.drop(columns=["Date & Time"])

    # Clean transaction amount and create amount-based features.
    if "Amount (MYR)" in df.columns:
        df["Amount (MYR)"] = (
            df["Amount (MYR)"]
            .astype(str)
            .str.replace("RM", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df["Amount (MYR)"] = pd.to_numeric(df["Amount (MYR)"], errors="coerce")

        # Log-transform: compresses the RM 300 vs RM 13,000 skew into a near-normal distribution.
        # Log transform reduces the effect of very large transaction amounts.
        df["log_amount"] = np.log1p(df["Amount (MYR)"])

        # Rounded amount flag: fraudsters frequently transact in round numbers (e.g. RM 5000.00, RM 10000.00).
        df["amount_is_round"] = (df["Amount (MYR)"] % 100 == 0).astype(int)

    # Income parsing
    # Convert income range text into numerical income features.
    if "Income Range" in df.columns:
        income_parsed = df["Income Range"].apply(parse_income_range)
        df["income_min"] = income_parsed.apply(lambda x: x[0])
        df["income_max"] = income_parsed.apply(lambda x: x[1])
        df["income_mid"] = income_parsed.apply(lambda x: x[2])
        df = df.drop(columns=["Income Range"])

    # Amount-to-income ratio
    # Compare transaction amount against customer income level.
    if "Amount (MYR)" in df.columns and "income_mid" in df.columns:
        df["amount_to_income_ratio"] = (
            df["Amount (MYR)"] / (df["income_mid"] + 1e-6)
        )
        # Indicates whether income information is available for the customer.
        df["has_income_data"] = df["income_mid"].notna().astype(int)

    # Drop columns unused by the ML model
    df = df.drop(columns=[
        "Transaction ID",
        "Merchant Name",
        "Card Expiration Date"
    ], errors="ignore")

    # Missing value handling
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = df.select_dtypes(include=["object"]).columns

    # These columns are intentionally allowed to keep NaN values here.
    # They are later handled by the final SimpleImputer in train_model.py.
    # and predict.py, ensuring consistent imputation after feature selection.
    protected_nan_cols = [
        "income_min", "income_max", "income_mid",
        "hours_since_last_txn",
        "cust_avg_amount", "cust_std_amount",
        "amount_zscore_cust", "amount_vs_cust_avg",
        "amount_to_income_ratio",
    ]

    # Fill missing values for normal numeric columns only.
    num_cols_to_fill = [
        col for col in num_cols if col not in protected_nan_cols
    ]

    df[num_cols_to_fill] = df[num_cols_to_fill].fillna(
        df[num_cols_to_fill].median()
    )

    # Replace missing categorical values with UNKNOWN before one-hot encoding.
    df[cat_cols] = df[cat_cols].fillna("UNKNOWN")

    # Convert categorical columns into numerical dummy variables.
    df = pd.get_dummies(df)

    # During prediction, align the feature columns with the selected training features.
    # Missing columns are filled with 0, and extra columns are removed.
    if not is_training and feature_columns is not None:
        df = df.reindex(columns=feature_columns, fill_value=0)

    return df