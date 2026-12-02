import pandas as pd
import sqlite3
from scipy.stats import ks_2samp
import os

class DriftDetector:
    def __init__(self, db_path, reference_data_path, p_value_threshold=0.05, drift_threshold_ratio=0.3):
        self.db_path = db_path
        self.reference_data_path = reference_data_path
        self.p_value_threshold = p_value_threshold
        self.drift_threshold_ratio = drift_threshold_ratio
        
        # Load reference data
        self.ref_df = pd.read_csv(self.reference_data_path)
        self.feature_cols = [c for c in self.ref_df.columns if c.startswith('feature')]
        
    def fetch_recent_logs(self, n_records=500):
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"Database not found at {self.db_path}")
            
        conn = sqlite3.connect(self.db_path)
        
        # Fetch the most recent N records
        query = f"SELECT * FROM prediction_logs ORDER BY id DESC LIMIT {n_records}"
        curr_df = pd.read_sql_query(query, conn)
        conn.close()
        
        return curr_df
        
    def detect_drift(self, n_records=500):
        curr_df = self.fetch_recent_logs(n_records)
        
        if len(curr_df) == 0:
            return {"error": "No data in prediction logs."}
            
        results = {}
        drifted_features = 0
        
        for feature in self.feature_cols:
            ref_data = self.ref_df[feature].dropna()
            curr_data = curr_df[feature].dropna()
            
            # Kolmogorov-Smirnov test for goodness of fit
            stat, p_value = ks_2samp(ref_data, curr_data)
            
            is_drifted = p_value < self.p_value_threshold
            if is_drifted:
                drifted_features += 1
                
            results[feature] = {
                "ks_stat": stat,
                "p_value": p_value,
                "drift_detected": is_drifted
            }
            
        drift_ratio = drifted_features / len(self.feature_cols)
        system_drifted = drift_ratio >= self.drift_threshold_ratio
        
        return {
            "feature_details": results,
            "drift_ratio": drift_ratio,
            "system_drift_detected": system_drifted,
            "records_analyzed": len(curr_df)
        }
