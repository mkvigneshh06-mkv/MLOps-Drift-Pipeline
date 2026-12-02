import sqlite3
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'data', 'predictions.db')

def get_db_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            feature_1 REAL,
            feature_2 REAL,
            feature_3 REAL,
            feature_4 REAL,
            feature_5 REAL,
            prediction INTEGER,
            probability REAL
        )
    ''')
    conn.commit()
    conn.close()

def log_prediction(features, prediction, probability):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO prediction_logs 
        (feature_1, feature_2, feature_3, feature_4, feature_5, prediction, probability)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (
        float(features[0]), 
        float(features[1]), 
        float(features[2]), 
        float(features[3]), 
        float(features[4]), 
        int(prediction), 
        float(probability)
    ))
    conn.commit()
    conn.close()

# Initialize DB when module is imported
init_db()
