# dags/kaggle_pipeline.py

from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import subprocess
import json
import sys
import os

# Include plugins directory in Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'plugins'))

# Import validator
try:
    from data_validator import TransactionValidator
    print("Imported TransactionValidator module successfully.")
except ImportError as e:
    print(f"ImportError: {e}")

    # Fallback validator
    class TransactionValidator:
        def clean_dataset(self, transactions):
            print("Fallback validator used (no cleaning applied).")
            return transactions


# ---------------------------------------------------------------------------
# Download Kaggle Data
# ---------------------------------------------------------------------------
def download_real_kaggle_data():
    print("Downloading Kaggle dataset...")

    try:
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "s4mmi3/sample-data",
            "SampleData.xlsx",
            pandas_kwargs={'sheet_name': 'Sheet1'}
        )

        print(f"Dataset loaded successfully: {len(df)} records, {df.shape[1]} columns.")
        print(f"Columns detected: {list(df.columns)}")

        # Convert dataset rows into transaction dictionaries
        raw_transactions = []
        for _, row in df.iterrows():
            raw_transactions.append({
                "transaction_id": str(row["transaction_id"]),
                "amount": row["amount"],
                "merchant": str(row["merchant"]),
                "card_hash": str(row["card_hash"]),
                "timestamp": str(row["timestamp"])
            })

        print(f"Prepared {len(raw_transactions)} raw transactions.")

        validator = TransactionValidator()
        cleaned_transactions = validator.clean_dataset(raw_transactions)

        if not cleaned_transactions:
            raise Exception("No valid transactions after cleaning.")

        print(f"Cleaned {len(cleaned_transactions)} valid transactions.")
        return cleaned_transactions

    except Exception as e:
        print(f"Pipeline error: {e}")
        print("Troubleshooting:")
        print("1. Ensure dataset exists: s4mmi3/sample-data")
        print("2. Check that SampleData.xlsx exists.")
        print("3. Check sheet name (Sheet1).")
        print("4. Validate column names.")
        raise e


# ---------------------------------------------------------------------------
# Analyze Cleaned Data
# ---------------------------------------------------------------------------
def analyze_real_data(**context):
    transactions = context['task_instance'].xcom_pull(task_ids='download_real_kaggle_data')

    if not transactions:
        raise Exception("No cleaned transactions received.")

    print("Analyzing cleaned transactions...")

    df = pd.DataFrame(transactions)

    print("Transaction Summary:")
    print(f"Total Valid Transactions: {len(df)}")
    print(f"Total Amount: {df['amount'].sum():.2f}")
    print(f"Average Amount: {df['amount'].mean():.2f}")
    print(f"Max Amount: {df['amount'].max():.2f}")
    print(f"Min Amount: {df['amount'].min():.2f}")
    print(f"Unique Merchants: {df['merchant'].nunique()}")
    print(f"Unique Cards: {df['card_hash'].nunique()}")

    print("Amount Distribution:")
    print(f"Below 100: {len(df[df['amount'] < 100])}")
    print(f"100 - 1000: {len(df[(df['amount'] >= 100) & (df['amount'] < 1000)])}")
    print(f"Above 1000: {len(df[df['amount'] >= 1000])}")

    top_merchants = df['merchant'].value_counts().head(5)
    print("Top 5 Merchants:")
    for m, count in top_merchants.items():
        print(f"{m}: {count} transactions")

    return transactions


# ---------------------------------------------------------------------------
# Inject Data into Blockchain (Simulated Real-Time)
# ---------------------------------------------------------------------------
def inject_real_data_to_blockchain(**context):
    import time
    from data_validator import TransactionValidator

    transactions = context['task_instance'].xcom_pull(task_ids='analyze_real_data')
    print(f"Injecting {len(transactions)} transactions into blockchain (simulated real-time)...")

    validator = TransactionValidator()
    test_network_path = "/home/user/CapcoFD/fabric-samples/test-network"
    successful = 0

    for tx in transactions:
        cleaned_tx = validator.process_realtime(tx)
        if not cleaned_tx:
            continue

        print(f"Processing transaction {cleaned_tx['transaction_id']}...")

        # Extract values in correct order
        tx_id = cleaned_tx["transaction_id"]
        card_hash = cleaned_tx["card_hash"]
        amount = cleaned_tx["amount"]
        merchant = cleaned_tx["merchant"]

        command = f"""
        cd {test_network_path}
        export PATH={test_network_path}/../bin:$PATH
        export FABRIC_CFG_PATH={test_network_path}/../config/
        export CORE_PEER_TLS_ENABLED=true
        export CORE_PEER_LOCALMSPID="Org1MSP"
        export CORE_PEER_TLS_ROOTCERT_FILE={test_network_path}/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt
        export CORE_PEER_MSPCONFIGPATH={test_network_path}/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp
        export CORE_PEER_ADDRESS=localhost:7051
        peer chaincode invoke -o localhost:7050 --ordererTLSHostnameOverride orderer.example.com --tls \
        --cafile "{test_network_path}/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem" \
        -C mychannel -n fraud \
        --peerAddresses localhost:7051 --tlsRootCertFiles "{test_network_path}/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt" \
        --peerAddresses localhost:9051 --tlsRootCertFiles "{test_network_path}/organizations/peerOrganizations/org2.example.com/peers/peer0.org2.example.com/tls/ca.crt" \
        -c '{{"function":"CreateAsset","Args":["{tx_id}", "{card_hash}", "{amount}", "{merchant}"]}}'
        """

        try:
            subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                executable="/bin/bash",
                check=True
            )
            print(f"Transaction {tx_id} successfully injected.")
            successful += 1
        except subprocess.CalledProcessError as e:
            print(f"Failed to inject {tx_id}: {e.stderr}")

        time.sleep(2)  # Simulating streaming interval

    print(f"Injection complete. Successful: {successful}/{len(transactions)}")
    validator.save_rejection_report()


# ---------------------------------------------------------------------------
# Verify Blockchain Data
# ---------------------------------------------------------------------------
def verify_real_data_in_blockchain(**context):
    print("Verifying blockchain data...")

    test_network_path = "/home/user/CapcoFD/fabric-samples/test-network"

    command = f"""
    cd {test_network_path}
    export PATH={test_network_path}/../bin:$PATH
    export FABRIC_CFG_PATH={test_network_path}/../config/
    export CORE_PEER_TLS_ENABLED=true
    export CORE_PEER_LOCALMSPID="Org1MSP"
    export CORE_PEER_TLS_ROOTCERT_FILE={test_network_path}/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt
    export CORE_PEER_MSPCONFIGPATH={test_network_path}/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp
    export CORE_PEER_ADDRESS=localhost:7051
    peer chaincode query -C mychannel -n fraud -c '{{"function":"GetAllAssets","Args":[]}}'
    """

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            executable="/bin/bash",
            check=True
        )

        if not result.stdout.strip():
            print("Blockchain returned no data.")
            return "No blockchain data found."

        try:
            assets = json.loads(result.stdout)
            print(f"Retrieved {len(assets)} assets from blockchain.")
            return f"{len(assets)} blockchain assets found."

        except json.JSONDecodeError:
            print("Failed to parse blockchain JSON output.")
            return "Blockchain returned invalid JSON."

    except subprocess.CalledProcessError as e:
        print(f"Blockchain query failed: {e}")
        return "Blockchain query error."


# ---------------------------------------------------------------------------
# DAG Definition
# ---------------------------------------------------------------------------
with DAG(
    "kaggle_real_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["kaggle", "blockchain", "cleaning", "pipeline"]
) as dag:

    download_task = PythonOperator(
        task_id="download_real_kaggle_data",
        python_callable=download_real_kaggle_data
    )

    analyze_task = PythonOperator(
        task_id="analyze_real_data",
        python_callable=analyze_real_data
    )

    blockchain_task = PythonOperator(
        task_id="inject_real_data_to_blockchain",
        python_callable=inject_real_data_to_blockchain
    )

    verify_task = PythonOperator(
        task_id="verify_real_data_in_blockchain",
        python_callable=verify_real_data_in_blockchain
    )

    download_task >> analyze_task >> blockchain_task >> verify_task
