import requests
import sqlite3
import os

API_URL = "http://127.0.0.1:8000"

def test_health():
    print("Testing /health endpoint...")
    try:
        resp = requests.get(f"{API_URL}/health")
        print(f"Status Code: {resp.status_code}")
        print(f"Response: {resp.json()}\n")
    except Exception as e:
        print(f"Error connecting to API: {e}\n")

def test_predict():
    print("Testing /predict endpoint...")
    payload = {
        "feature_1": -1.5,
        "feature_2": 2.1,
        "feature_3": 0.5,
        "feature_4": -0.2,
        "feature_5": 1.1
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload)
        print(f"Status Code: {resp.status_code}")
        print(f"Response: {resp.json()}\n")
    except Exception as e:
        print(f"Error connecting to API: {e}\n")

def check_db():
    print("Checking database for logged prediction...")
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DB_PATH = os.path.join(BASE_DIR, 'mlops_pipeline', 'data', 'predictions.db')
    
    if not os.path.exists(DB_PATH):
        print(f"Database not found at {DB_PATH}")
        return
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 1")
        row = cursor.fetchone()
        
        if row:
            print("Successfully retrieved log from DB:")
            col_names = [description[0] for description in cursor.description]
            for name, val in zip(col_names, row):
                print(f"  {name}: {val}")
        else:
            print("No records found in database.")
    except Exception as e:
        print(f"Error reading database: {e}")
        
    conn.close()

if __name__ == "__main__":
    test_health()
    test_predict()
    check_db()
