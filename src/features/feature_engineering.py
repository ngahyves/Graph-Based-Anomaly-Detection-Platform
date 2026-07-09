# src/features/feature_engineering.py

# =========================================================
# IMPORTS & PROJECT ROOT SETUP
# =========================================================
import os
import sys
import yaml
import pandas as pd
import numpy as np
from pathlib import Path

# Setting up the root of the project
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from config.logging import get_logger

# Initialize Logger
logger = get_logger(__name__)

# =========================================================
# FEATURE ENGINEERING FUNCTIONS
# =========================================================

def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renames raw PaySim columns into standardized industry terminology."""
    logger.info("Renaming data columns...")
    df = df.copy()
    
    #Rename the columns
    df = df.rename(columns={
        "nameOrig": "sender_id",
        "nameDest": "recipient_id",
        "oldbalanceOrg": "old_balance_sender",
        "newbalanceOrig": "new_balance_sender",
        "oldbalanceDest": "old_balance_receiver",
        "newbalanceDest": "new_balance_receiver"
    })
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts cyclic and operational time features from the 'step' column."""
    logger.info("Adding temporal features...")
    df = df.copy()
    
    #Creating temporal variables
    # Hour of day (0–23)
    df["hour"] = (df["step"] % 24).astype(int)

    # Day of week (Monday–Sunday)
    df["day_of_week"] = ((df["step"] // 24) % 7).replace({
        0: "Monday",
        1: "Tuesday",
        2: "Wednesday",
        3: "Thursday",
        4: "Friday",
        5: "Saturday",
        6: "Sunday"
    }).astype("object")

    # Day of month (1–31)
    df["day_of_month"] = ((df["step"] // 24) % 31 + 1).astype(int)

    # Week of month (1–5)
    df["week_of_month"] = df["day_of_month"].apply(lambda x: (x - 1) // 7 + 1).astype(int)

    # Weekend indicator (0/1)
    df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)
    
    return df
def add_balance_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Computes mathematical gaps between transaction amounts and balance states."""
    logger.info("Adding balance anomaly features...")
    df = df.copy()
    df["sender_balance_diff"] = df["old_balance_sender"] - df["amount"] - df["new_balance_sender"]
    df["receiver_balance_diff"] = df["old_balance_receiver"] + df["amount"] - df["new_balance_receiver"]
    return df

def add_behavioral_profiles(df: pd.DataFrame, stats=None) -> tuple:
    """
    Generate behavioral features without data leakage.
    Stats is like history of each row
    """
    logger.info("Extracting behavioral profiles (Tenure, Freq, Ratios)...")
    df = df.copy()
    
    # 1. If we are in train set (stats=None) we learn the behaviours
    if stats is None:
        stats = {
            'sender_freq': df.groupby('sender_id')['sender_id'].count(),
            'recipient_freq': df.groupby('recipient_id')['recipient_id'].count(),
            'sender_first': df.groupby('sender_id')['step'].min(),
            'recipient_first': df.groupby('recipient_id')['step'].min()
        }
    
    # 2. APPLYING HABITS (applies to TRAIN and TEST)
    # We use .map() so that the TEST accounts inherit the frequency learned from TRAIN
    df['sender_freq'] = df['sender_id'].map(stats['sender_freq']).fillna(0)
    df['recipient_freq'] = df['recipient_id'].map(stats['recipient_freq']).fillna(0)
    
    # Calculating tenure using the reported date of first appearance
    df['sender_tenure'] = df['step'] - df['sender_id'].map(stats['sender_first']).fillna(df['step'])
    df['recipient_tenure'] = df['step'] - df['recipient_id'].map(stats['recipient_first']).fillna(df['step'])
    
    # 3. Locally computed features (do not require global history)
    df['balance_ratio'] = np.where(df['old_balance_sender'] > 0, df['amount'] / df['old_balance_sender'], 0.0)
    df['balance_ratio'] = df['balance_ratio'].clip(0.0, 1.0)
    
    # 4. Categorization of amount
    quantiles = [0, 5000, 50000, 200000, np.inf]
    labels = ['Small', 'Medium', 'Large', 'Critical_Threshold']
    df['amount_category'] = pd.cut(df['amount'], bins=quantiles, labels=labels, include_lowest=True)
    df['amount_category'] = df['amount_category'].astype('category')
        
    return df, stats
# =========================================================
# MAIN PIPELINE EXECUTION
# =========================================================
def main():
    config_path = project_root / "config" / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    input_path = project_root / config["paths"]["ingested_raw_data"]
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_parquet(input_path)
    
    # 1. TEMPORAL SPLIT
    split_step = 594 
    train_df = df[df["step"] <= split_step].copy()
    test_df = df[df["step"] > split_step].copy()
    
    # 2. RUN PIPELINE WITH STATS MANAGEMENT
    def run_pipeline(dataframe, set_name, stats=None):
        logger.info(f"Processing features for {set_name} set...")
        dataframe = rename_columns(dataframe)
        dataframe = add_temporal_features(dataframe)
        dataframe = add_balance_anomalies(dataframe)
        # We give the stats and retrieve the updated dictionary
        dataframe, stats = add_behavioral_profiles(dataframe, stats=stats)
        return dataframe, stats

    # TRAIN : stats=None, so it calculates the new stats
    train_processed, train_stats = run_pipeline(train_df, "TRAIN", stats=None)
    
    # TEST : We pass `train_stats`, so it uses the learned stats
    test_processed, _ = run_pipeline(test_df, "TEST", stats=train_stats)
    
    # 3. SAVING
    train_processed.to_parquet(processed_dir / "train_features.parquet", index=False)
    test_processed.to_parquet(processed_dir / "test_features.parquet", index=False)
    
    logger.info("Feature engineering workflow executed safely.")
    
if __name__ == "__main__":
    main()