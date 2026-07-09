"""
src/models/anomaly_detection.py
Description: MLflow pipeline for Fraud Detection, Anomaly Benchmarking & Dual Clustering (K-Means vs HDBSCAN).
"""

import os
import gc
import yaml
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# ML & Clustering Packages
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, roc_auc_score, davies_bouldin_score
import hdbscan

# Tracking & MLOps
import mlflow
import mlflow.sklearn

from config.logging import get_logger

logger = get_logger(__name__)


class FraudDetectionPipeline:

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
        self.seed = self.config["validation"]["reproducibility"]["seed"]
        
        # Feature Groups based on your summary
        self.exclude_cols = ['sender_id', 'recipient_id', 'isFraud', 'isFlaggedFraud', 'day_of_week', 'step']
        self.business_features = [
            'amount', 'sender_balance_diff', 'receiver_balance_diff',
            'balance_ratio', 'sender_freq', 'recipient_freq',
            'hour_sin', 'hour_cos', 'day_of_week_sin', 'day_of_week_cos'
        ]
        
        # Configure MLflow Experiment name
        mlflow.set_experiment(self.config["project"]["name"])

    def _load_config(self) -> dict:
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Missing configuration at {self.config_path}")
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def load_data(self) -> tuple:
        """Loads train and test partitions matching your path schema."""
        train_path = Path("data/processed/X_train_network_features.parquet")
        test_path = Path(self.config["paths"]["test_processed_data"])
        
        logger.info("Loading preprocessed datasets...")
        df_train = pd.read_parquet(train_path)
        df_test = pd.read_parquet(test_path)
        return df_train, df_test

    def _log_classification_metrics(self, y_test: pd.Series, y_pred: np.ndarray):
        """Helper to extract and log standard precision, recall, and f1 to MLflow."""
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        
        fraud_key = None
        for key in ['1', 1, 'Fraud (1)']:
            if key in report:
                fraud_key = key
                break
                
        if fraud_key is not None:
            mlflow.log_metric("precision_fraud", float(report[fraud_key]["precision"]))
            mlflow.log_metric("recall_fraud", float(report[fraud_key]["recall"]))
            mlflow.log_metric("f1_fraud", float(report[fraud_key]["f1-score"]))
        else:
            logger.warning("Minority fraud class keys not detected in classification report dict.")

    def run_anomaly_benchmarking(self, df_train: pd.DataFrame, df_test: pd.DataFrame):
        """Part I: Runs Baseline iForest, Business iForest, and Benchmarks models via MLflow."""
        logger.info("\n=== STARTING PART I: ANOMALY DETECTION & BENCHMARKING ===")
        
        y_train = df_train['isFraud'].astype('int8')
        y_test = df_test['isFraud'].astype('int8')
        baseline_contamination = float(y_train.sum() / len(y_train))
        
        # --- 1. RUN: BASELINE ISOLATION FOREST ---
        with mlflow.start_run(run_name="iForest_Baseline_All_Features"):
            mlflow.log_param("model_type", "IsolationForest")
            mlflow.log_param("feature_scope", "all_available_features")
            mlflow.log_param("contamination", baseline_contamination)
            
            common_features = [
                col for col in df_train.columns 
                if col in df_test.columns and col not in self.exclude_cols
            ]
            
            logger.info(f"Baseline training with {len(common_features)} features (Train) and {len(common_features)} features (Test).")
            
            X_train_all = df_train[common_features].astype('float32')
            X_test_all = df_test[common_features].astype('float32')
            
            clf = IsolationForest(n_estimators=150, contamination=baseline_contamination, random_state=self.seed, n_jobs=-1)
            clf.fit(X_train_all)
            
            preds_raw = clf.predict(X_test_all)
            y_pred = np.where(preds_raw == -1, 1, 0)
            
            self._log_classification_metrics(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, -clf.decision_function(X_test_all))
            mlflow.log_metric("test_roc_auc", roc_auc)
            
            logger.info("\n==================== BASELINE REPORT ====================")
            print(classification_report(y_test, y_pred, target_names=["Legitimate (0)", "Fraud (1)"], zero_division=0))
            logger.info(f"Baseline ROC AUC: {roc_auc:.4f}\n")
            
            del X_train_all, X_test_all
            gc.collect()

        # --- 2. RUN: OPERATION BUSINESS FEATURES BENCHMARK ---
        X_train_biz = df_train[self.business_features].astype('float32')
        X_test_biz = df_test[self.business_features].astype('float32')
        
        X_train_sampled = X_train_biz.sample(min(20000, len(X_train_biz)), random_state=self.seed)
        
        models = {
            "Isolation_Forest_Business": IsolationForest(n_estimators=150, contamination=0.03, max_samples=0.2, random_state=self.seed, n_jobs=-1),
            "One_Class_SVM_Sampled": OneClassSVM(kernel='rbf', gamma='scale', nu=0.03),
            "Local_Outlier_Factor_Sampled": LocalOutlierFactor(n_neighbors=20, contamination=0.03, novelty=True, n_jobs=-1)
        }
        
        for name, model in models.items():
            with mlflow.start_run(run_name=name):
                mlflow.log_param("features", "business_only")
                mlflow.log_param("target_contamination", 0.03)
                
                logger.info(f"Training benchmark model: {name}...")
                if "Sampled" in name:
                    model.fit(X_train_sampled)
                else:
                    model.fit(X_train_biz)
                    output_dir = Path(__file__).parent
                    model_path = output_dir / "isolation_forest_production.pkl"
                    
                    logger.info(f"Saving serialized model artifact to: {model_path}")
                    joblib.dump(model, model_path)
                    mlflow.log_artifact(str(model_path))
                
                preds_raw = model.predict(X_test_biz)
                y_pred = np.where(preds_raw == -1, 1, 0)
                
                self._log_classification_metrics(y_test, y_pred)
                
                if hasattr(model, "decision_function"):
                    scores = -model.decision_function(X_test_biz)
                    roc_auc = roc_auc_score(y_test, scores)
                    mlflow.log_metric("test_roc_auc", roc_auc)
                    
                logger.info(f"\n==================== {name.upper()} REPORT ====================")
                print(classification_report(y_test, y_pred, target_names=["Legitimate (0)", "Fraud (1)"], zero_division=0))
                if hasattr(model, "decision_function"):
                    logger.info(f"{name} ROC AUC: {roc_auc:.4f}\n")

    def run_clustering_analysis(self, df_train: pd.DataFrame):
        """Part II: Runs comparative clustering analysis using KMeans and HDBSCAN."""
        logger.info("\n=== STARTING PART II: CLUSTERING ANALYSIS (K-MEANS vs HDBSCAN) ===")
        
        # Sample for clustering to prevent RAM overflow during internal metrics calculation
        df_sample = df_train.sample(min(30000, len(df_train)), random_state=self.seed).copy()
        X_cluster = df_sample[self.business_features].astype('float32')
        
        os.makedirs("reports", exist_ok=True)

        # --- 1. RUN: K-MEANS CLUSTERING ---
        with mlflow.start_run(run_name="KMeans_Centroid_Analysis"):
            n_clusters = 5  # standard value
            mlflow.log_param("algorithm", "KMeans")
            mlflow.log_param("n_clusters", n_clusters)
            
            logger.info(f"Running K-Means partition (k={n_clusters})...")
            kmeans = KMeans(n_clusters=n_clusters, random_state=self.seed, n_init=10)
            kmeans_labels = kmeans.fit_predict(X_cluster)
            
            df_sample['kmeans_cluster'] = kmeans_labels
            
            # Metrics
            mlflow.log_metric("inertia", float(kmeans.inertia_))
            km_db_score = davies_bouldin_score(X_cluster, kmeans_labels)
            mlflow.log_metric("davies_bouldin_score", km_db_score)
            
            # Profiling logic matching your summary
            km_sizes = df_sample['kmeans_cluster'].value_counts().sort_index()
            km_density = km_sizes / km_sizes.sum()
            km_fraud = df_sample.groupby('kmeans_cluster')['isFraud'].mean()
            
            km_summary = pd.DataFrame({
                'cluster_size': km_sizes,
                'density_distribution': km_density,
                'fraud_rate_allocation': km_fraud
            })
            km_summary.to_csv("reports/kmeans_cluster_summary.csv")
            mlflow.log_artifact("reports/kmeans_cluster_summary.csv")
            
            logger.info("=== K-MEANS METRICS GENERATED ===")
            print(km_summary.to_string())

        # --- 2. RUN: HDBSCAN CLUSTERING ---
        with mlflow.start_run(run_name="HDBSCAN_Density_Analysis"):
            mlflow.log_param("algorithm", "HDBSCAN")
            mlflow.log_param("min_cluster_size", 50)
            mlflow.log_param("min_samples", 10)
            
            logger.info("Running HDBSCAN density partition...")
            clusterer = hdbscan.HDBSCAN(min_cluster_size=50, min_samples=10, metric='euclidean')
            hdb_labels = clusterer.fit_predict(X_cluster)
            
            df_sample['hdb_cluster'] = hdb_labels
            
            # Metrics (Noise exclusion -1)
            valid_mask = hdb_labels != -1
            if valid_mask.sum() > 0:
                hdb_db_score = davies_bouldin_score(X_cluster[valid_mask], hdb_labels[valid_mask])
                mlflow.log_metric("davies_bouldin_score", hdb_db_score)
                logger.info(f"HDBSCAN Davies-Bouldin Score (excluding noise): {hdb_db_score:.4f}")

            # Profiling summaries
            hdb_sizes = df_sample['hdb_cluster'].value_counts().sort_index()
            hdb_density = hdb_sizes / hdb_sizes.sum()
            hdb_fraud = df_sample.groupby('hdb_cluster')['isFraud'].mean()
            
            hdb_summary = pd.DataFrame({
                'cluster_size': hdb_sizes,
                'density_distribution': hdb_density,
                'fraud_rate_allocation': hdb_fraud
            })
            hdb_summary.to_csv("reports/hdbscan_cluster_summary.csv")
            mlflow.log_artifact("reports/hdbscan_cluster_summary.csv")
            
            logger.info("\n=== HDBSCAN METRICS GENERATED ===")
            print(hdb_summary.to_string())

    def run_pipeline(self):
        df_train, df_test = self.load_data()
        self.run_anomaly_benchmarking(df_train, df_test)
        self.run_clustering_analysis(df_train)
        logger.info("\n=== OPERATIONAL PIPELINE TRACKED SUCCESSFULLY ===")


if __name__ == "__main__":
    pipeline = FraudDetectionPipeline()
    pipeline.run_pipeline()