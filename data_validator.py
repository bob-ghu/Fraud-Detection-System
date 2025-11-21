# plugins/data_validator.py

import json
from datetime import datetime


class TransactionValidator:
    """
    Validates and cleans financial transaction data.
    Supports both batch pipelines (Airflow) and real-time ingestion (Kafka/FastAPI).
    Produces rejection logs for audit and monitoring.
    """

    def __init__(self, strict=True):
        """
        strict=True → reject transactions with minor formatting issues
        strict=False → attempt autocorrection where possible
        """
        self.rejection_log = []
        self.strict = strict

    # ------------------------------------------------------------------
    # Validate a single transaction (used by both batch + real-time)
    # ------------------------------------------------------------------
    def validate_transaction(self, tx):
        """
        Validate a single transaction.
        Returns: (errors, cleaned_tx)
        """
        errors = []

        # Required fields
        required_fields = ["transaction_id", "amount", "merchant", "card_hash", "timestamp"]
        for field in required_fields:
            if field not in tx or tx[field] in [None, ""]:
                errors.append(f"Missing field: {field}")

        if errors:
            return errors, None
        
        import uuid
        # Special handling for transaction_id (auto-generate)
        transaction_id = tx.get("transaction_id")
        if not transaction_id or str(transaction_id).strip() == "":
            transaction_id = uuid.uuid4().hex     # generate safe unique ID
            auto_generated = True
        else:
            auto_generated = False

        # Amount validation
        try:
            amount = float(tx["amount"])
            if amount <= 0:
                errors.append("Amount must be positive")
        except (ValueError, TypeError):
            errors.append("Invalid amount format")

        # Merchant validation
        merchant = str(tx["merchant"]).strip()
        if len(merchant) < 2:
            errors.append("Invalid merchant name")

        # Card hash validation
        card_hash = str(tx["card_hash"]).strip()
        if len(card_hash) < 8:
            errors.append("Invalid card_hash format")

        # Timestamp validation
        timestamp = str(tx["timestamp"]).strip()
        if not timestamp:
            errors.append("Missing timestamp")
        else:
            try:
                datetime.fromisoformat(timestamp.replace("Z", ""))
            except Exception:
                errors.append("Invalid timestamp format (expected ISO8601)")

        if errors:
            return errors, None

        # Build cleaned transaction
        cleaned = {
            "transaction_id": transaction_id,
            "amount": amount,
            "merchant": merchant,
            "card_hash": card_hash,
            "timestamp": timestamp,
            "risk_score": tx.get("risk_score", 0.0),
            "source": tx.get("source", "unknown"),
            "validation_status": "PASSED",
        }
        if auto_generated:
            cleaned["auto_generated_id"] = True

        return [], cleaned

    # ------------------------------------------------------------------
    # Batch cleaning (used in Airflow pipelines)
    # ------------------------------------------------------------------
    def clean_dataset(self, raw_transactions):
        """
        Validate and clean a list of transactions.
        Returns only valid/cleaned transactions.
        """
        cleaned = []
        total = len(raw_transactions)

        print("Starting batch cleaning...")

        for idx, tx in enumerate(raw_transactions):
            errors, cleaned_tx = self.validate_transaction(tx)

            if errors:
                self._log_rejection(idx, tx, errors)
                print(f"Rejected record #{idx}: {errors}")
            else:
                cleaned.append(cleaned_tx)
                print(f"Accepted record #{idx}: {cleaned_tx['transaction_id']}")

        self._generate_summary_report(total, cleaned)
        return cleaned

    # ------------------------------------------------------------------
    # Real-time processing utility
    # ------------------------------------------------------------------
    def process_realtime(self, tx):
        """
        Validate a single transaction in a real-time data stream.
        Returns cleaned transaction or None if rejected.
        """
        errors, cleaned_tx = self.validate_transaction(tx)

        if errors:
            self._log_rejection(-1, tx, errors)
            print(f"Real-time rejection: {errors}")
            return None

        return cleaned_tx

    # ------------------------------------------------------------------
    # Internal: track rejected transactions
    # ------------------------------------------------------------------
    def _log_rejection(self, index, tx, errors):
        self.rejection_log.append({
            "index": index,
            "transaction": tx,
            "errors": errors,
            "action": "REJECTED",
        })

    # ------------------------------------------------------------------
    # Summary report for batch mode
    # ------------------------------------------------------------------
    def _generate_summary_report(self, total, cleaned):
        rejected = len(self.rejection_log)
        accepted = len(cleaned)
        success_rate = (accepted / total * 100) if total > 0 else 0

        print("\n" + "-" * 60)
        print("DATA CLEANING SUMMARY")
        print("-" * 60)
        print(f"Total transactions: {total}")
        print(f"Accepted: {accepted}")
        print(f"Rejected: {rejected}")
        print(f"Success rate: {success_rate:.1f}%")

        # Error breakdown
        error_counts = {}
        for entry in self.rejection_log:
            for e in entry["errors"]:
                error_counts[e] = error_counts.get(e, 0) + 1

        if error_counts:
            print("\nError Breakdown:")
            for error, count in error_counts.items():
                print(f" - {error}: {count} occurrences")

        print("-" * 60 + "\n")

    # ------------------------------------------------------------------
    # Export rejection report as JSON
    # ------------------------------------------------------------------
    def save_rejection_report(self, filename="rejected_transactions.json"):
        with open(filename, "w") as f:
            json.dump(self.rejection_log, f, indent=2)

        print(f"Rejection report saved to {filename}")
