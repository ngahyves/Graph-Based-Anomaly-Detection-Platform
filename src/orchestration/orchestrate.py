import yaml
import logging
from prefect import flow, task
from pathlib import Path

# Importing modules
from src.data.ingest import PaySimIngestor
from src.features.feature_engineering import (
    rename_columns, add_temporal_features, 
    add_balance_anomalies, add_behavioral_profiles
)
from src.data.preprocessor import PaySimPreprocessor
from src.models.network_analysis import NetworkAnalyzer
from src.models.anomaly_detection import FraudDetectionPipeline

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================================================
# TASKS
# =========================================================

@task(name="Ingestion", retries=1)
def task_ingestion(cfg_path: str):
    ingestor = PaySimIngestor(config_path=Path(cfg_path))
    return ingestor.run()

@task(name="Feature Engineering")
def task_feature_engineering(df, stats=None):
    df = rename_columns(df)
    df = add_temporal_features(df)
    df = add_balance_anomalies(df)
    df, updated_stats = add_behavioral_profiles(df, stats=stats)
    return df, updated_stats

@task(name="Preprocessing")
def task_preprocessing(df, cfg_path: str):
    with open(cfg_path, "r") as f:
        config_dict = yaml.safe_load(f)
    preprocessor = PaySimPreprocessor(config=config_dict) 
    preprocessor.fit(df)
    return preprocessor.transform(df)

@task(name="Network Analysis")
def task_network_analysis(cfg_path: str):
    analyzer = NetworkAnalyzer(config_path=cfg_path)
    return analyzer.run_pipeline()

@task(name="Anomaly Detection")
def task_anomaly_detection(df, cfg_path: str): 
    detector = FraudDetectionPipeline(config_path=cfg_path)
    return detector.run_pipeline()

# =========================================================
# FLOW
# =========================================================

@flow(name="MLOps_Fraud_Detection_Pipeline")
def run_full_pipeline():
    # Define path
    cfg_path = "config/config.yaml"
    
    # 1. Ingestion 
    raw_data = task_ingestion(cfg_path)
    
    # 2. temporal split
    split_step = 594 
    train_df = raw_data[raw_data["step"] <= split_step].copy()
    test_df = raw_data[raw_data["step"] > split_step].copy()
    
    # 3. Feature Engineering
    train_feat, train_stats = task_feature_engineering(train_df, stats=None)
    # test_feat, _ = task_feature_engineering(test_df, stats=train_stats) # if needed after
    
    # 4. Pipeline
    processed_train = task_preprocessing(train_feat, cfg_path)
    network_enriched = task_network_analysis(cfg_path)
    results = task_anomaly_detection(network_enriched, cfg_path)
    
    logger.info("Pipeline completed successfully.")
    return results

if __name__ == "__main__":
    run_full_pipeline() 