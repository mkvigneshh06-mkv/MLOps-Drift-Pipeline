import os
import pandas as pd
import sqlite3
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'data', 'predictions.db')
REF_DATA_PATH = os.path.join(BASE_DIR, 'data', 'reference_data.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
ACTIVE_MODEL_PATH = os.path.join(MODELS_DIR, 'active_model.pkl')
BASELINE_MODEL_PATH = os.path.join(MODELS_DIR, 'baseline_model.pkl')
VERSION_PATH = os.path.join(MODELS_DIR, 'model_version.txt')

def run_retraining():
    print("Starting retraining process...")
    
    # 1. Load reference data
    ref_df = pd.read_csv(REF_DATA_PATH)
    
    # 2. Load recent production data
    conn = sqlite3.connect(DB_PATH)
    prod_df = pd.read_sql_query("SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 1000", conn)
    conn.close()
    
    if len(prod_df) < 50:
        print("Not enough production data to retrain.")
        return False, "Not enough data"
        
    # Treat predictions as target (pseudo-labeling) for demonstration
    feature_cols = [c for c in prod_df.columns if c.startswith('feature')]
    prod_features = prod_df[feature_cols].copy()
    prod_features['target'] = prod_df['prediction']
    
    # 3. Combine datasets
    combined_df = pd.concat([ref_df, prod_features], ignore_index=True)
    
    X = combined_df.drop('target', axis=1)
    y = combined_df['target']
    
    # Create holdout validation set
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Train Candidate Model
    candidate_model = RandomForestClassifier(n_estimators=100, random_state=42)
    candidate_model.fit(X_train, y_train)
    
    candidate_preds = candidate_model.predict(X_val)
    candidate_f1 = f1_score(y_val, candidate_preds)
    
    # 5. Load and Evaluate Active Model for comparison
    active_model = joblib.load(ACTIVE_MODEL_PATH) if os.path.exists(ACTIVE_MODEL_PATH) else joblib.load(BASELINE_MODEL_PATH)
    active_preds = active_model.predict(X_val)
    active_f1 = f1_score(y_val, active_preds)
    
    print(f"Active Model F1: {active_f1:.4f}")
    print(f"Candidate Model F1: {candidate_f1:.4f}")
    
    # 6. Compare and Hot-swap if better or within 5% tolerance (due to pseudo-label noise)
    if candidate_f1 >= (active_f1 * 0.95):
        print("Candidate model is acceptable. Promoting to active.")
        
        # Determine new version
        current_version = "v1"
        if os.path.exists(VERSION_PATH):
            with open(VERSION_PATH, 'r') as f:
                current_version = f.read().strip()
                
        try:
            v_num = int(current_version.replace('v', ''))
            new_version = f"v{v_num + 1}"
        except:
            new_version = "v2"
            
        # Save new active model and version
        joblib.dump(candidate_model, ACTIVE_MODEL_PATH)
        with open(VERSION_PATH, 'w') as f:
            f.write(new_version)
            
        print(f"Upgraded active model to {new_version}")
        return True, new_version
    else:
        print("Candidate model is worse. Discarding.")
        return False, "Candidate model performance worse than active model"

if __name__ == "__main__":
    run_retraining()
