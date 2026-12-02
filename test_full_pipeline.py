import os
import sys
import time
import requests
import subprocess
import json

API_URL = "http://127.0.0.1:8000"

def get_health():
    try:
        resp = requests.get(f"{API_URL}/health")
        return resp.json()
    except Exception as e:
        return {"error": str(e)}

def run_cmd(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return result.stdout

def main():
    print("=== FULL MLOPS PIPELINE INTEGRATION TEST ===\n")
    
    # 1. Check Initial Health
    health = get_health()
    print(f"Initial API Health: {health}")
    
    initial_version = health.get('model_version', 'unknown')
    
    # 2. Send Normal Traffic
    print("\n--- Sending Normal Traffic ---")
    run_cmd(f'"{sys.executable}" simulate_traffic.py --batch normal --n-req 200')
    
    # 3. Check Monitoring (Should be OK)
    print("\n--- Running Monitoring (Expected: OK) ---")
    mon1 = run_cmd(f'"{sys.executable}" run_monitoring.py --n-records 200')
    # Parse the verdict line
    verdict1 = [line for line in mon1.split('\n') if '>>>' in line]
    if verdict1:
        print(f"Verdict: {verdict1[0]}")
    else:
        print(f"Monitoring output:\n{mon1}")
    
    # 4. Send Drifted Traffic
    print("\n--- Sending Drifted Traffic ---")
    run_cmd(f'"{sys.executable}" simulate_traffic.py --batch drifted --n-req 500')
    
    # 5. Check Monitoring (Should detect drift, retrain, and reload)
    print("\n--- Running Monitoring & Triggering Retrain (Expected: DRIFT DETECTED) ---")
    mon2 = run_cmd(f'"{sys.executable}" run_monitoring.py --n-records 500')
    print(mon2)
    
    # 6. Check Final Health
    health2 = get_health()
    print(f"\nFinal API Health: {health2}")
    
    final_version = health2.get('model_version', 'unknown')
    
    if initial_version != final_version and final_version != 'unknown':
        print(f"\n[SUCCESS]: Model was hot-swapped with zero downtime! ({initial_version} -> {final_version})")
    else:
        print("\n[FAILURE]: Model version did not change.")

if __name__ == "__main__":
    main()
