import os
import sqlite3
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Imports from mlops_pipeline
from mlops_pipeline.monitoring.drift_detector import DriftDetector
from mlops_pipeline.pipelines.retrain import run_retraining

# Setup Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'mlops_pipeline', 'data', 'predictions.db')
REF_DATA_PATH = os.path.join(BASE_DIR, 'mlops_pipeline', 'data', 'reference_data.csv')
DRIFT_DATA_PATH = os.path.join(BASE_DIR, 'mlops_pipeline', 'data', 'incoming_data_drifted.csv')
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="MLOps Drift & Retraining Dashboard",
    page_icon="⚡",
    layout="wide"
)

# Custom CSS styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1E222A;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Helper Functions
def fetch_api_health():
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {"status": "offline", "model_version": "unknown", "model_loaded": False}

def fetch_prediction_logs(limit=1000):
    expected_cols = ["id", "timestamp", "feature_1", "feature_2", "feature_3", "feature_4", "feature_5", "prediction", "probability"]
    if not os.path.exists(DB_PATH):
        return pd.DataFrame(columns=expected_cols)
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query(f"SELECT * FROM prediction_logs ORDER BY id DESC LIMIT {limit}", conn)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame(columns=expected_cols)

def get_total_inferences():
    if not os.path.exists(DB_PATH):
        return 0
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM prediction_logs")
        count = cursor.fetchone()[0]
        conn.close()
        return count
    except Exception:
        return 0

def check_system_drift(n_records=500):
    if not os.path.exists(DB_PATH) or not os.path.exists(REF_DATA_PATH):
        return {"system_drift_detected": False, "drift_ratio": 0.0, "details": {}}
    try:
        detector = DriftDetector(DB_PATH, REF_DATA_PATH)
        res = detector.detect_drift(n_records=n_records)
        if "error" in res:
            return {"system_drift_detected": False, "drift_ratio": 0.0, "details": {}}
        return res
    except Exception as e:
        return {"system_drift_detected": False, "drift_ratio": 0.0, "details": {}, "error": str(e)}

def send_simulated_batch(df_source, n_req=50):
    if len(df_source) == 0:
        return 0
    sample_df = df_source.sample(n=min(n_req, len(df_source)), replace=False)
    success = 0
    progress_bar = st.progress(0)
    for idx, (_, row) in enumerate(sample_df.iterrows()):
        payload = {
            "feature_1": float(row['feature_1']),
            "feature_2": float(row['feature_2']),
            "feature_3": float(row['feature_3']),
            "feature_4": float(row['feature_4']),
            "feature_5": float(row['feature_5'])
        }
        try:
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=2)
            if r.status_code == 200:
                success += 1
        except Exception:
            pass
        progress_bar.progress((idx + 1) / len(sample_df))
    progress_bar.empty()
    return success

# Main Dashboard Layout
st.title("⚡ MLOps Real-Time Drift Detection & Hot-Swap Retraining Dashboard")
st.markdown("Monitor API health, feature distributions, data drift alerts, and trigger zero-downtime hot-swapping.")

# Refresh controls in sidebar
st.sidebar.header("⚙️ Dashboard Settings")
if st.sidebar.button("🔄 Refresh Dashboard Data", use_container_width=True):
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### System Information")
st.sidebar.write(f"**FastAPI URL**: `{API_URL}`")
st.sidebar.write(f"**Database**: `predictions.db`")
st.sidebar.write(f"**Baseline Reference**: `reference_data.csv`")

# Fetch Current Metrics
health_data = fetch_api_health()
total_logs = get_total_inferences()
drift_data = check_system_drift(n_records=500)
system_drift = drift_data.get("system_drift_detected", False)

# Top KPI Metric Cards
col1, col2, col3, col4 = st.columns(4)

with col1:
    api_status = health_data.get("status", "offline")
    if api_status == "healthy":
        st.metric(label="API Status", value="HEALTHY 🟢", delta="Online")
    else:
        st.metric(label="API Status", value="OFFLINE 🔴", delta="Connection Error", delta_color="inverse")

with col2:
    mod_ver = health_data.get("model_version", "unknown")
    st.metric(label="Active Model Version", value=mod_ver.upper(), delta="Hot-Swappable")

with col3:
    st.metric(label="Total Inferences Logged", value=f"{total_logs:,}", delta=f"{total_logs} records")

with col4:
    drift_pct = drift_data.get("drift_ratio", 0.0) * 100
    if system_drift:
        st.metric(label="System Drift Status", value="DRIFT ALERT 🚨", delta=f"{drift_pct:.1f}% drifted", delta_color="inverse")
    else:
        st.metric(label="System Drift Status", value="STABLE 🟢", delta=f"{drift_pct:.1f}% drifted")

st.markdown("---")

# Interactive Traffic Simulator Section
st.subheader("🧪 Traffic Simulator & Retraining Controls")
ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)

with ctrl_col1:
    st.markdown("#### Baseline Traffic")
    if st.button("Inject Normal Batch (50 requests)", type="primary"):
        if os.path.exists(REF_DATA_PATH):
            ref_df = pd.read_csv(REF_DATA_PATH)
            sent = send_simulated_batch(ref_df, n_req=50)
            st.success(f"Successfully sent {sent}/50 normal prediction requests!")
            st.rerun()
        else:
            st.error("Reference data file missing.")

with ctrl_col2:
    st.markdown("#### Perturbed / Drifted Traffic")
    if st.button("Inject Drifted Batch (50 requests)"):
        if os.path.exists(DRIFT_DATA_PATH):
            drift_df = pd.read_csv(DRIFT_DATA_PATH)
            sent = send_simulated_batch(drift_df, n_req=50)
            st.warning(f"Successfully sent {sent}/50 drifted prediction requests!")
            st.rerun()
        else:
            st.error("Drifted data file missing.")

with ctrl_col3:
    st.markdown("#### Automated Retraining Pipeline")
    if st.button("Trigger Drift Check & Retrain"):
        with st.spinner("Analyzing data drift and running retraining pipeline..."):
            cur_drift = check_system_drift(n_records=500)
            if cur_drift.get("system_drift_detected", False) or cur_drift.get("drift_ratio", 0) > 0:
                st.info("Data drift detected! Retraining model...")
                success, new_version = run_retraining()
                if success:
                    try:
                        reload_resp = requests.post(f"{API_URL}/reload-model", timeout=3)
                        if reload_resp.status_code == 200:
                            st.balloons()
                            st.success(f"Model upgraded and hot-swapped to {new_version} on the running API!")
                        else:
                            st.error(f"Retrained new version {new_version}, but API reload failed.")
                    except Exception as ex:
                        st.error(f"Failed to notify API: {ex}")
                else:
                    st.warning(f"Retraining completed but did not promote: {new_version}")
            else:
                st.success("No critical drift detected. Model retraining skipped.")
        st.rerun()

st.markdown("---")

# Visualizations Section
st.subheader("📊 Live Feature Distribution & Prediction Analytics")
viz_tab1, viz_tab2 = st.tabs(["📉 Feature Distribution vs Baseline", "📈 Prediction Logs Timeline"])

logs_df = fetch_prediction_logs(limit=1000)

with viz_tab1:
    v_col1, v_col2 = st.columns([1, 3])
    
    feature_cols = [f"feature_{i}" for i in range(1, 6)]
    selected_feature = v_col1.selectbox("Select Feature to Analyze:", feature_cols, index=0)
    
    if os.path.exists(REF_DATA_PATH) and len(logs_df) > 0:
        ref_df = pd.read_csv(REF_DATA_PATH)
        
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=ref_df[selected_feature],
            name="Baseline Reference",
            opacity=0.6,
            marker_color="#1f77b4",
            nbinsx=30
        ))
        fig.add_trace(go.Histogram(
            x=logs_df[selected_feature],
            name="Recent Production Inferences",
            opacity=0.6,
            marker_color="#ff7f0e",
            nbinsx=30
        ))
        
        fig.update_layout(
            title=f"Distribution Comparison for {selected_feature}",
            barmode="overlay",
            xaxis_title=selected_feature,
            yaxis_title="Frequency",
            template="plotly_dark",
            height=400,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        v_col2.plotly_chart(fig, use_container_width=True)
    elif len(logs_df) == 0:
        v_col2.info("No production inferences logged yet. Inject traffic to visualize distribution.")
    else:
        v_col2.error("Reference data file missing.")

with viz_tab2:
    if len(logs_df) > 0:
        # Prepare graph data
        timeline_df = logs_df.copy()
        if "timestamp" in timeline_df.columns:
            timeline_df['timestamp'] = pd.to_datetime(timeline_df['timestamp'])
            timeline_df = timeline_df.sort_values("timestamp")
        
        fig_time = px.scatter(
            timeline_df,
            x="timestamp" if "timestamp" in timeline_df.columns else timeline_df.index,
            y="probability",
            color="prediction",
            hover_data=["prediction", "probability", "feature_1", "feature_2"],
            title="Inference Confidence Probabilities Over Time",
            template="plotly_dark",
            height=400
        )
        st.plotly_chart(fig_time, use_container_width=True)
    else:
        st.info("No prediction data available for timeline plot.")

st.markdown("---")

# Recent Logs Data Table
st.subheader("📋 Recent Prediction Logs (Last 15 Records)")
if len(logs_df) > 0:
    st.dataframe(
        logs_df.head(15),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("Prediction log database is currently empty.")
