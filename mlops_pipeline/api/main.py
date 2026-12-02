from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
import numpy as np
import datetime
from mlops_pipeline.api.database import log_prediction

app = FastAPI(title="MLOps Drift Pipeline API", version="1.0")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'active_model.pkl')
VERSION_PATH = os.path.join(BASE_DIR, 'models', 'model_version.txt')

model = None
model_version = "unknown"
last_updated = None

def load_active_model():
    global model, model_version, last_updated
    try:
        model = joblib.load(MODEL_PATH)
        if os.path.exists(VERSION_PATH):
            with open(VERSION_PATH, 'r') as f:
                model_version = f.read().strip()
        else:
            model_version = "v1"
        last_updated = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"Loaded model {model_version} from {MODEL_PATH}")
        return True
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False

# Load initially
load_active_model()

class Features(BaseModel):
    feature_1: float
    feature_2: float
    feature_3: float
    feature_4: float
    feature_5: float

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_version": model_version,
        "last_updated": last_updated
    }

@app.post("/reload-model")
def reload_model():
    success = load_active_model()
    if success:
        return {"status": "success", "message": f"Successfully reloaded model version {model_version}"}
    else:
        raise HTTPException(status_code=500, detail="Failed to reload model.")

@app.post("/predict")
def predict(features: Features):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
        
    feature_values = [
        features.feature_1,
        features.feature_2,
        features.feature_3,
        features.feature_4,
        features.feature_5
    ]
    
    input_data = np.array([feature_values])
    pred = model.predict(input_data)[0]
    
    probs = model.predict_proba(input_data)[0]
    prob = probs[int(pred)] 
    
    log_prediction(feature_values, pred, prob)
    
    return {
        "prediction": int(pred),
        "probability": float(prob)
    }
