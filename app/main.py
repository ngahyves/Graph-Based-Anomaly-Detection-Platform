"""
app/main.py
Description: Production FastAPI interface accepting RAW PaySim transactions.
Fully integrated with Pandera quality checks, dynamic features mapping, and network lookups.
"""

import yaml
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Import pipelines and quality checks
from src.data.preprocessor import PaySimPreprocessor, _sign_log_transform
from src.data.quality_checks import validate_raw_data
import sys
# Help uvicorn to find preprocessor
sys.modules['__main__'].PaySimPreprocessor = PaySimPreprocessor
sys.modules['__main__']._sign_log_transform = _sign_log_transform

# ============================================================
# 0. Load Configuration & Production Artifacts
# ============================================================
ROOT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = ROOT_DIR / "config" / "config.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

MODEL_PATH = ROOT_DIR / "src" / "models" / "isolation_forest_production.pkl"
PREPROCESSOR_PATH = ROOT_DIR / "src" / "data" / "preprocessor.pkl" 
LOOKUP_PATH = ROOT_DIR / "data" / "processed" / "network_lookup.parquet"

if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists() or not LOOKUP_PATH.exists():
    raise FileNotFoundError("Critical production artifacts (model, preprocessor or lookup table) are missing.")

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)
MODEL_FEATURES = config["model_features"]

print("Loading network topology database into memory...")
network_lookup_db = pd.read_parquet(LOOKUP_PATH).set_index('account_id')


# ============================================================
# Local Explainability using variable's bounds 
# ============================================================
def explain_transaction_anomaly(X_final_df: pd.DataFrame) -> dict:
    """
    Analyzes anomalous features based on extreme deviations (Z-score surrogate).
    Provides rapid local explainability in production for Isolation Forest.
    """
    signals = {}
    row = X_final_df.iloc[0]
    """Since the API receives transactions one at a time,
    the X_final_df array contains only one row (index 0).
     We extract this row to analyze its columns.
    """
    
    # 1. Check Amount anomalies (Assuming standardized features mean ~0, std ~1)
    #A value greater than 2.0 or 1.5 represents a very rare event, given that we used a standard scaler
    if 'amount' in row.index and row['amount'] > 2.0:
        signals['amount'] = "Transaction volume scales significantly outside expected baseline thresholds."
    
    # 2. Check Network Graph Topological anomalies
    #If the standardized value exceeds 1.5, the account is abnormally centered. 
    if 'nw_pagerank' in row.index and row['nw_pagerank'] > 1.5:
        signals['nw_pagerank'] = "High network centrality footprint. Connected to hyper-active transactional hubs."
    #A very low value (< -1.0) indicates that the account behaves in an unusual and isolated manner within the graph.
    if 'nw_clustering' in row.index and row['nw_clustering'] < -1.0:
        signals['nw_clustering'] = "Unusual peripheral positioning inside the interaction graph structure."

    # 3. Dynamic Fallback: capture top 2 most divergent numerical components if custom rules are quiet
    if not signals:
        top_deviations = X_final_df.abs().iloc[0].nlargest(2)
        for feature, val in top_deviations.items():
            signals[str(feature)] = f"Statistical out-of-bounds component identified (Magnitude: {round(float(val), 2)})."
            
    return signals
# ============================================================
# 1. FastAPI Application Setup
# ============================================================
app = FastAPI(
    title=config["project"]["name"].replace("_", " ").title(),
    description="Real-time Inference API with Integrated Graph Topologies",
    version=config["project"]["version"]
)

# ============================================================
# 2. Input Schema (RAW PaySim Column Structure for API)
# ============================================================
class RawTransaction(BaseModel):
    step: int = Field(..., example=1)
    type: str = Field(..., example="TRANSFER")
    amount: float = Field(..., example=9839.64)
    nameOrig: str = Field(..., example="C123456789")
    oldbalanceOrg: float = Field(..., example=170136.0)
    newbalanceOrig: float = Field(..., example=160296.36)
    nameDest: str = Field(..., example="C987654321")
    oldbalanceDest: float = Field(..., example=5000.0)
    newbalanceDest: float = Field(..., example=14839.64) 

# ============================================================
# 3. Core Inference Endpoint
# ============================================================
@app.post("/predict")
def predict(transaction: RawTransaction):
    try:
        # 1. Convert payload to DataFrame and force target default flags for raw_schema compliance
        raw_df = pd.DataFrame([transaction.dict()])
        raw_df["isFraud"] = 0
        raw_df["isFlaggedFraud"] = 0
        
        # 2. Pandera Validation Level 1: Raw Schema Control
        validate_raw_data(raw_df)
        
        # 3. Feature Engineering Layer to satisfy 'feature_engineering_schema'
        # Renaming Columns
        df_enriched = raw_df.rename(columns={
            "nameOrig": "sender_id",
            "oldbalanceOrg": "old_balance_sender",
            "newbalanceOrig": "new_balance_sender",
            "nameDest": "recipient_id",
            "oldbalanceDest": "old_balance_receiver",
            "newbalanceDest": "new_balance_receiver"
        }).copy()
        
        # Temporal engineering maps
        day_val = int((transaction.step // 24) % 31 + 1) 
        df_enriched["hour"] = int(transaction.step % 24)
        df_enriched["day_of_week"] = "Monday"  # Dynamic fallback example
        df_enriched["day_of_month"] = day_val
        df_enriched["week_of_month"] = int((day_val - 1) // 7 + 1)
        df_enriched["is_weekend"] = 0

        
        # Balance differences
        df_enriched["sender_balance_diff"] = transaction.oldbalanceOrg - transaction.amount - transaction.newbalanceOrig
        df_enriched["receiver_balance_diff"] = transaction.oldbalanceDest + transaction.amount - transaction.newbalanceDest
        
        # Real-time / Context features lookup or defaults
        sender = transaction.nameOrig
        s_stats = network_lookup_db.loc[sender] if sender in network_lookup_db.index else None
        if isinstance(s_stats, pd.DataFrame):
            s_stats = s_stats.iloc[0]
        
        df_enriched["sender_freq"] = 1
        df_enriched["recipient_freq"] = 1
        df_enriched["sender_tenure"] = 0
        df_enriched["recipient_tenure"] = 0
        df_enriched['balance_ratio'] = np.where(transaction.oldbalanceOrg > 0,
            transaction.amount / transaction.oldbalanceOrg, 0.0)
        df_enriched['balance_ratio'] = float(np.clip(df_enriched['balance_ratio'].iloc[0], 0.0, 1.0))
        
        # Simple rule-based categorization matching Pandera bounds
        if transaction.amount < 1000:
            df_enriched["amount_category"] = "Small"
        elif transaction.amount < 50000:
            df_enriched["amount_category"] = "Medium"
        elif transaction.amount < 200000:
            df_enriched["amount_category"] = "Large"
        else:
            df_enriched["amount_category"] = "Critical_Threshold"

        # 4. Step 4: Run Preprocessor 
        X_preprocessed = preprocessor.transform(df_enriched)
        
        # Inject structural network metrics needed by the final Isolation Forest model
        if s_stats is not None:
            stats_row = s_stats.to_frame().T.iloc[0] if isinstance(s_stats, pd.Series) else s_stats.iloc[0]
    
            X_preprocessed['nw_pagerank'] = float(stats_row['nw_pagerank'])
            X_preprocessed['nw_clustering'] = float(stats_row['nw_clustering'])
            X_preprocessed['nw_community'] = int(stats_row['nw_community'])
        else:
            X_preprocessed['nw_pagerank'] = 0.0
            X_preprocessed['nw_clustering'] = 0.0
            X_preprocessed['nw_community'] = -1
        # 5. Final Filtering against config.yaml features
        X_final = X_preprocessed[MODEL_FEATURES].astype('float32')
        
        # 6. Model Predict
        score = model.decision_function(X_final)[0]
        flag = model.predict(X_final)[0]
        decision = "ANOMALY_ALERT" if flag == -1 else "CLEARED"
        
        # 7. Local Explainability Trigger
        fraud_signals = {}
        if decision == "ANOMALY_ALERT":
            fraud_signals = explain_transaction_anomaly(X_final)
        
        return {
            "transaction_status": decision,
            "anomaly_score": float(score),
            "anomaly_flag": int(flag),
            "fraud_signals": fraud_signals,
            "model_version": config["project"]["version"],
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Inference Failure: {str(e)}")
    
# ============================================================
# 4. Operational Endpoints
# ============================================================

@app.get("/health")
def health_check():
    """
    Operational health monitoring endpoint
    Validates that all core analytical artifacts are loaded in memory.
    """
    return {
        "status": "healthy",
        "environment": config["project"].get("env", "production"),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "components": {
            "config_loaded": True,
            "model_loaded": model is not None,
            "preprocessor_loaded": preprocessor is not None,
            "network_lookup_db_records": len(network_lookup_db)
        },
        "model_metadata": {
            "version": config["project"].get("version", "1.0.0"),
            "features_required": len(MODEL_FEATURES)
        }
    }