# Phase 1 Setup Script
import os
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# Create necessary directories
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'api'), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'monitoring'), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'pipelines'), exist_ok=True)

def generate_data():
    print("Generating synthetic dataset...")
    # Generate synthetic classification data
    X, y = make_classification(
        n_samples=2000, 
        n_features=5, 
        n_informative=3, 
        n_redundant=1, 
        random_state=42,
        weights=[0.7, 0.3] # slightly imbalanced to make it realistic
    )
    
    # Feature names
    feature_names = [f"feature_{i}" for i in range(1, 6)]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Split into reference (train) and future incoming data
    df_reference, df_incoming = train_test_split(df, test_size=0.3, random_state=42)
    
    # Introduce drift in incoming data
    # Perturb feature_1 and feature_2 significantly to simulate drift
    df_incoming_drifted = df_incoming.copy()
    df_incoming_drifted['feature_1'] = df_incoming_drifted['feature_1'] + np.random.normal(2.0, 1.0, size=len(df_incoming_drifted))
    df_incoming_drifted['feature_2'] = df_incoming_drifted['feature_2'] * 1.5
    
    # Save to CSV
    ref_path = os.path.join(DATA_DIR, 'reference_data.csv')
    inc_path = os.path.join(DATA_DIR, 'incoming_data_drifted.csv')
    df_reference.to_csv(ref_path, index=False)
    df_incoming_drifted.to_csv(inc_path, index=False)
    print(f"Saved reference data to {ref_path}")
    print(f"Saved drifted incoming data to {inc_path}")
    
    return ref_path, inc_path

def train_baseline_model(ref_data_path):
    print("\nTraining baseline model...")
    df = pd.read_csv(ref_data_path)
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Train-val split for evaluation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train a baseline Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds)
    
    print(f"Baseline Model - Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
    
    # Save artifact
    model_path = os.path.join(MODEL_DIR, 'baseline_model.pkl')
    joblib.dump(model, model_path)
    print(f"Saved baseline model to {model_path}")

if __name__ == "__main__":
    ref_path, inc_path = generate_data()
    train_baseline_model(ref_path)
    print("\nPhase 1 setup complete.")
