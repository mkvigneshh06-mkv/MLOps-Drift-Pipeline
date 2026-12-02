import os
import argparse
import requests
from mlops_pipeline.monitoring.drift_detector import DriftDetector
from mlops_pipeline.pipelines.retrain import run_retraining

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'mlops_pipeline', 'data', 'predictions.db')
REF_DATA_PATH = os.path.join(BASE_DIR, 'mlops_pipeline', 'data', 'reference_data.csv')
API_URL = "http://127.0.0.1:8000"

def main():
    parser = argparse.ArgumentParser(description="Run Data Drift Monitoring")
    parser.add_argument("--n-records", type=int, default=500, help="Number of recent records to analyze")
    args = parser.parse_args()

    print("========================================")
    print("   MLOPS DRIFT MONITORING SUB-SYSTEM    ")
    print("========================================")
    print(f"Analyzing last {args.n_records} records...")

    detector = DriftDetector(DB_PATH, REF_DATA_PATH)
    
    try:
        results = detector.detect_drift(n_records=args.n_records)
        
        if "error" in results:
            print(f"Error: {results['error']}")
            return
            
        print(f"Records successfully analyzed: {results['records_analyzed']}\n")
        
        print(f"{'Feature':<15} | {'p-value':<10} | {'Status'}")
        print("-" * 40)
        
        for feature, metrics in results['feature_details'].items():
            p_val = metrics['p_value']
            status = "DRIFTED" if metrics['drift_detected'] else "OK"
            print(f"{feature:<15} | {p_val:<10.4f} | {status}")
            
        print("-" * 40)
        drift_percentage = results['drift_ratio'] * 100
        print(f"Overall Drift Ratio: {drift_percentage:.2f}%")
        
        print("\n=== SYSTEM VERDICT ===")
        if results['system_drift_detected']:
            print(">>> DRIFT DETECTED: RETRAINING REQUIRED <<<")
            print("Triggering retraining pipeline...")
            success, message = run_retraining()
            if success:
                print(f"Retraining successful (New Version: {message}). Notifying API to reload model...")
                resp = requests.post(f"{API_URL}/reload-model")
                if resp.status_code == 200:
                    print(f"Successfully upgraded to Model Version {message} on the server.")
                else:
                    print(f"Failed to hot-swap on API: {resp.text}")
            else:
                print(f"Retraining did not result in an upgrade: {message}")
        else:
            print(">>> SYSTEM OK <<<")
            
    except Exception as e:
        print(f"Failed to run monitoring: {e}")

if __name__ == "__main__":
    main()
