import os
import pandas as pd
import requests
import time
import argparse

API_URL = "http://127.0.0.1:8000/predict"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DATA_PATH = os.path.join(BASE_DIR, 'mlops_pipeline', 'data', 'reference_data.csv')
INCOMING_DATA_PATH = os.path.join(BASE_DIR, 'mlops_pipeline', 'data', 'incoming_data_drifted.csv')

def send_traffic(df, n_requests, delay_ms=50):
    # Sample n_requests rows
    if n_requests > len(df):
        n_requests = len(df)
        
    sample_df = df.sample(n=n_requests, replace=False)
    
    success_count = 0
    for _, row in sample_df.iterrows():
        payload = {
            "feature_1": row['feature_1'],
            "feature_2": row['feature_2'],
            "feature_3": row['feature_3'],
            "feature_4": row['feature_4'],
            "feature_5": row['feature_5']
        }
        
        try:
            resp = requests.post(API_URL, json=payload)
            if resp.status_code == 200:
                success_count += 1
            # Sleep slightly to simulate real traffic and give FastAPI breathing room
            time.sleep(delay_ms / 1000.0)
        except Exception as e:
            print(f"Request failed: {e}")
            break
            
    print(f"Successfully sent {success_count}/{n_requests} requests.")

def main():
    parser = argparse.ArgumentParser(description="Simulate API Traffic")
    parser.add_argument("--batch", choices=["normal", "drifted", "both"], default="both")
    parser.add_argument("--n-req", type=int, default=300)
    args = parser.parse_args()

    if args.batch in ["normal", "both"]:
        print("\n--- Sending NORMAL traffic (from reference data) ---")
        ref_df = pd.read_csv(REF_DATA_PATH)
        send_traffic(ref_df, args.n_req)
        
    if args.batch in ["drifted", "both"]:
        print("\n--- Sending DRIFTED traffic (from incoming_data_drifted.csv) ---")
        drift_df = pd.read_csv(INCOMING_DATA_PATH)
        send_traffic(drift_df, args.n_req)

if __name__ == "__main__":
    main()
